#!/usr/bin/env python3
"""S2K residual-lower Push-FALCON worker.

This worker intentionally has no path to an S2J checkpoint.  Every process
loads the two recovered official actors, freezes those modules, and (for
training modes) optimizes only a fresh lower residual MLP.
"""
from __future__ import annotations

import argparse
import hashlib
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
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
CAP_SOURCE = Path("/root/autodl-tmp/robotics/runs/s2h_runner_recovery_physics_only_20260821_225300/S2H_SAFE_QTARGET_ENVELOPE.json")
AUTHORITY_SOURCE = Path("/root/autodl-tmp/robotics/runs/g1_access_push/stage2/s2_03t_action_authority_20260728_165102/reference_audit.json")
CAP_DEFAULT = 0.02  # .005 rad at action_scale=.25, from the registered 50-Hz rate cap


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


def sha_module(module) -> str:
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        t = value.detach().contiguous().cpu()
        h.update(name.encode())
        h.update(str(t.dtype).encode())
        h.update(str(tuple(t.shape)).encode())
        h.update(t.numpy().tobytes())
    return h.hexdigest()


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def actor_payload(path: Path, key: str, dim: int):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("official_onnx_sha256") != ONNX_SHA:
        raise RuntimeError("S2K_OFFICIAL_ONNX_PROVENANCE_MISMATCH")
    if payload.get("body_key") != key or int(payload.get("action_dim", -1)) != dim:
        raise RuntimeError("S2K_RECOVERED_ACTOR_DIMENSION_MISMATCH")
    if int(payload.get("actor_observation_dim", -1)) != 575 or payload.get("critic_present") or payload.get("optimizer_present"):
        raise RuntimeError("S2K_RECOVERED_ACTOR_NOT_CLEAN_OFFICIAL")
    return payload


def load_beta(root: Path, requested):
    if requested is not None:
        return float(requested)
    contract = root / "S2K_RESIDUAL_CAP_CONTRACT.json"
    if contract.is_file():
        return float(json.loads(contract.read_text())["beta_scalar_action"])
    return CAP_DEFAULT


def write_cap_contract(root: Path, beta: float):
    # This is deliberately a registered telemetry-derived cap, not a tuned
    # training hyperparameter: 50-Hz dt=.02, action_scale=.25, and the
    # archived stable-action authority's .005-rad/control-step allowance.
    payload = {
        "schema": "S2K_RESIDUAL_CAP_CONTRACT_V1",
        "beta_scalar_action": float(beta),
        "beta_per_joint_action": [float(beta)] * 15,
        "action_bounds": [-1.0, 1.0],
        "action_scale_rad": 0.25,
        "control_hz": 50,
        "dt_s": 0.02,
        "max_residual_joint_offset_rad": float(beta * 0.25),
        "max_residual_change_rad_per_control_step": float(beta * 0.25),
        "derivation": "registered S2-03 finite action-authority .005 rad/control-step cap divided by official action_scale .25",
        "no_auto_expand": True,
        "official_stable_qtarget_envelope": str(CAP_SOURCE),
        "finite_action_authority_audit": str(AUTHORITY_SOURCE),
        "official_action_telemetry_provenance": "S2B P0b/P5 stable policy-action traces",
    }
    dump(root / "S2K_RESIDUAL_CAP_CONTRACT.json", payload)
    return payload


def build_config(num_envs: int, iterations: int):
    import hydra
    from omegaconf import OmegaConf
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
    postures, _ = load_postures()
    OmegaConf.update(cfg, "env._target_", "falcon_g1.s2k_backend.S2KPushTask", force_add=True)
    OmegaConf.update(cfg, "algo._target_", "falcon_g1.s2k_backend.S2KResidualPPO", force_add=True)
    OmegaConf.update(cfg, "env.config.apply_force_in_physics_step", False, force_add=True)
    OmegaConf.update(cfg, "env.config.random_force_prob", 0.0, force_add=True)
    OmegaConf.update(cfg, "env.config.max_force_estimation", False, force_add=True)
    OmegaConf.update(cfg, "env.config.update_apply_force_phase", False, force_add=True)
    OmegaConf.update(cfg, "env.config.residual_upper_body_action", True, force_add=True)
    OmegaConf.update(cfg, "env.config.fix_upper_body_prob", 0.0, force_add=True)
    OmegaConf.update(cfg, "env.config.stage_a.mode", "POSTURE", force_add=True)
    dummy = {name: {"upper14": [0.0] * 14, "waist_pitch_rad": 0.0} for name in ("Z074_BETA08", "Z074_BETA06", "Z072_BETA08")}
    OmegaConf.update(cfg, "env.config.stage_a.postures", dummy, force_add=True)
    OmegaConf.update(cfg, "env.config.stage_a.anchor_total", 0.30, force_add=True)
    OmegaConf.update(cfg, "env.config.stage_a.physical_palm_aux_enabled", False, force_add=True)
    template = {
        "position": [0.38, 0.0, -0.054], "half_separation": 0.17,
        "normal_world": [1.0, 0.0, 0.0], "standoff_m": 0.38,
        "contact_height_m": 0.6146, "static_clearance_m": 0.07624613079838227,
    }
    OmegaConf.update(cfg, "env.config.stage_a.s2j", {
        "rho_max": 1.0, "transition_s": 2.0, "reference_rate": 0.20,
        "joint_rate_limit_rad_s": 2.0, "joint_acc_limit_rad_s2": 12.0,
        "lower_kl_lambda": 0.0, "virtual_clearance_m": template["static_clearance_m"],
        "push_target_body": template,
    }, force_add=True)
    # Keep the official lower/upper reward groups and scales exactly as
    # composed above.  No S2J task reward is appended or substituted.
    OmegaConf.update(cfg, "domain_rand.push_robots", False, force_add=True)
    for name in ("randomize_pd_gain", "randomize_friction", "randomize_link_mass", "randomize_base_mass", "randomize_base_com", "randomize_torque_rfi", "randomize_rfi_lim", "randomize_ctrl_delay"):
        OmegaConf.update(cfg, f"domain_rand.{name}", False, force_add=True)
    OmegaConf.update(cfg, "rewards.force_scale_curriculum", False, force_add=True)
    OmegaConf.update(cfg, "rewards.only_positive_rewards", False, force_add=True)
    OmegaConf.update(cfg, "algo.config.num_learning_iterations", int(iterations), force_add=True)
    OmegaConf.update(cfg, "algo.config.save_interval", 10000000, force_add=True)
    OmegaConf.update(cfg, "algo.config.schedule", "fixed", force_add=True)
    # Only lower residual parameters are optimized.  Upper actor LR is still
    # recorded for contract completeness but its branch is hard-frozen.
    OmegaConf.update(cfg, "algo.config.actor_learning_rate", 1.0e-5, force_add=True)
    OmegaConf.update(cfg, "algo.config.critic_learning_rate", 1.0e-4, force_add=True)
    pre_process_config(cfg)
    return cfg


def load_official(algo):
    lower = actor_payload(ART / "lower_actor_recovered.pt", "lower_body", 15)
    upper = actor_payload(ART / "upper_actor_recovered.pt", "upper_body", 14)
    algo.actors["lower_body"].load_state_dict(lower["actor_state_dict"], strict=True)
    algo.actors["upper_body"].load_state_dict(upper["actor_state_dict"], strict=True)
    return lower, upper


def canary(env, algo, seconds=3.0):
    import torch
    obs = env.reset_all()
    steps = max(1, int(round(seconds / float(env.dt))))
    vx, pe, ne, done_trace = [], [], [], []
    for _ in range(steps):
        with torch.no_grad():
            actions = algo.act_inference(obs["actor_obs"])
        obs, _, done, _ = env.step({"actions": actions})
        vx.append(float(env.base_lin_vel[:, 0].mean().item()))
        pe.append(float(env.s2j_last_errors["position"].mean().item()))
        ne.append(float(torch.rad2deg(env.s2j_last_errors["normal"]).mean().item()))
        done_trace.append(bool(done.any().item()))
        if done_trace[-1]:
            break
    tail = max(1, int(round(2.0 / float(env.dt))))
    metrics = env.s2j_canary_metrics()
    metrics.update({
        "steps": len(vx), "root_vx_mean_mps": float(np.mean(vx)) if vx else 0.0,
        "root_vx_last2s_mps": float(np.mean(vx[-tail:])) if vx else 0.0,
        "palm_position_error_mean_m": float(np.mean(pe)) if pe else None,
        "palm_position_error_last2s_m": float(np.mean(pe[-tail:])) if pe else None,
        "palm_normal_error_mean_deg": float(np.mean(ne)) if ne else None,
        "palm_normal_error_last2s_deg": float(np.mean(ne[-tail:])) if ne else None,
        "fall": bool(any(done_trace)),
        "terminated_steps": int(sum(done_trace)),
    })
    metrics["continuous_canary"] = bool(
        not metrics["fall"] and 0.24 <= metrics["root_vx_last2s_mps"] <= 0.36
        and (metrics["palm_position_error_last2s_m"] if False else metrics["palm_position_error_last2s_m"] if "palm_position_error_last2s_m" in metrics else 999.0) <= 0.05
        and metrics["palm_normal_error_last2s_deg"] <= 15.0
        and metrics["virtual_nonpalm_clearance_m"] >= 0.03
    )
    return metrics


def finite_module(module):
    import torch
    return all(bool(torch.isfinite(p).all().item()) for p in module.parameters())


def save_checkpoint(algo, root: Path, label: str, metadata):
    path = root / "checkpoints" / f"{label}_iter{int(algo.current_learning_iteration):04d}.pt"
    path.parent.mkdir(parents=True, exist_ok=True)
    algo.save(str(path), infos={"provenance": "S2K_OFFICIAL_FROZEN_BASE_RESIDUAL"})
    side = dict(metadata)
    side.update({"checkpoint": str(path), "sha256": file_sha(path), "saved_unix_s": time.time()})
    dump(path.with_suffix(path.suffix + ".json"), side)
    return side


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=("baseline", "smoke", "train", "canary"), required=True)
    ap.add_argument("--num-envs", type=int, required=True)
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--beta", type=float, default=None)
    ap.add_argument("--resume", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--deadline-epoch", type=float, default=1.0e30)
    args = ap.parse_args()
    root = args.run_root.resolve(); stage = root / "training" / args.label; stage.mkdir(parents=True, exist_ok=True)
    result = {"status": "FAIL", "mode": args.mode, "label": args.label, "num_envs": args.num_envs, "training_started": False}
    app = env = algo = None
    try:
        import torch
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
        from isaaclab.app import AppLauncher
        launch_parser = argparse.ArgumentParser(add_help=False); AppLauncher.add_app_launcher_args(launch_parser)
        launch_args, _ = launch_parser.parse_known_args([])
        launch_args.num_envs = int(args.num_envs); launch_args.headless = True; launch_args.seed = int(args.seed)
        app = AppLauncher(launch_args).app
        import falcon_g1.stage_a_isaacsim_runtime  # noqa: F401
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        cfg = build_config(args.num_envs, args.iterations)
        OmegaConf.save(cfg, stage / "resolved_config.yaml", resolve=True)
        beta = load_beta(root, args.beta)
        cap = write_cap_contract(root, beta)
        os.chdir(FALCON)
        env = instantiate(config=cfg.env, device="cuda:0")
        algo = instantiate(device="cuda:0", env=env, config=cfg.algo, log_dir=str(stage))
        from falcon_g1.s2k_backend import S2KPushTask, S2KResidualPPO
        if not isinstance(env, S2KPushTask) or not isinstance(algo, S2KResidualPPO):
            raise RuntimeError("S2K_TARGET_INSTANTIATION_MISMATCH")
        algo.setup()
        load_official(algo)
        # Hash the real recovered actor modules before any wrapper is made.
        official_lower_hash = sha_module(algo.actors["lower_body"])
        official_upper_hash = sha_module(algo.actors["upper_body"])
        algo.install_s2k_lower_residual(beta)
        lower_base_hash_before = sha_module(algo.actors["lower_body"].base_actor)
        upper_hash_before = sha_module(algo.actors["upper_body"])
        if lower_base_hash_before != official_lower_hash or upper_hash_before != official_upper_hash:
            raise RuntimeError("S2K_BASE_HASH_CHANGED_DURING_INSTALL")
        # Baseline uses the same current observation and compares the wrapper's
        # actual clipped action against the clipped recovered action.
        if args.mode == "baseline":
            obs = env.reset_all()
            actor_obs = obs["actor_obs"]
            with torch.no_grad():
                raw_base = algo.actors["lower_body"].base_actor.act_inference(actor_obs)
                wrapped = algo.actors["lower_body"].act_inference(actor_obs)
            clipped_base = torch.clamp(raw_base, -1.0, 1.0)
            result["baseline"] = {
                "beta": float(beta), "raw_max_abs_action_difference": float((wrapped - raw_base).abs().max().item()),
                "plant_action_max_abs_difference": float((wrapped - clipped_base).abs().max().item()),
                "delta_max_abs": float(algo.actors["lower_body"]._last_delta_action.abs().max().item()),
                "equivalent_to_frozen_falcon_plant_action": bool(torch.allclose(wrapped, clipped_base, atol=1e-7, rtol=0.0)),
            }
            metrics = canary(env, algo)
            result["baseline"]["canary"] = metrics
            result["status"] = "PASS" if result["baseline"]["equivalent_to_frozen_falcon_plant_action"] else "FAIL"
            result["base_hashes"] = {"official_lower": official_lower_hash, "official_upper": official_upper_hash,
                                      "lower_base_before": lower_base_hash_before, "upper_before": upper_hash_before,
                                      "lower_base_after": sha_module(algo.actors["lower_body"].base_actor), "upper_after": sha_module(algo.actors["upper_body"])}
            dump(stage / "baseline.json", result)
        else:
            if args.resume is not None:
                resume = args.resume.resolve()
                if not resume.is_file():
                    raise RuntimeError("S2K_RESUME_CHECKPOINT_MISSING")
                # This can only load an S2K checkpoint; no S2J path is accepted.
                side = resume.with_suffix(resume.suffix + ".json")
                if not side.is_file() or json.loads(side.read_text()).get("provenance") != "S2K_OFFICIAL_FROZEN_BASE_RESIDUAL":
                    raise RuntimeError("S2K_RESUME_PROVENANCE_MISMATCH")
                algo.load(str(resume))
            if args.mode == "canary":
                result["canary"] = canary(env, algo)
                result["status"] = "PASS"
            else:
                complete = algo.learn_bounded(args.iterations, args.deadline_epoch)
                stats = algo.stage_a_iteration_stats[-int(args.iterations):]
                finite_stats = bool(stats) and all(all(bool(v) for v in s.get("finite", {}).values()) for s in stats)
                lower = algo.actors["lower_body"]
                grad = [s.get("grad_norm", {}).get("lower_body", {}) for s in stats]
                residual_delta = float(torch.linalg.vector_norm(torch.cat([p.detach().flatten() for p in lower.residual.parameters()])).item())
                result["smoke_or_train"] = {"updates_completed": len(stats), "complete": bool(complete), "finite_stats": finite_stats,
                    "residual_parameter_norm": residual_delta, "lower_grad_norm": grad,
                    "upper_actor_updates": False, "stats": stats}
                result["base_hashes"] = {"official_lower": official_lower_hash, "official_upper": official_upper_hash,
                    "lower_base_before": lower_base_hash_before, "upper_before": upper_hash_before,
                    "lower_base_after": sha_module(lower.base_actor), "upper_after": sha_module(algo.actors["upper_body"]),
                    "lower_base_unchanged": sha_module(lower.base_actor) == lower_base_hash_before,
                    "upper_unchanged": sha_module(algo.actors["upper_body"]) == upper_hash_before}
                grad_nonzero = any(float(g.get("actor", 0.0)) > 0.0 and np.isfinite(float(g.get("actor", 0.0))) for g in grad)
                result["smoke_or_train"]["residual_grad_nonzero"] = bool(grad_nonzero)
                result["status"] = "PASS" if complete and len(stats) == int(args.iterations) and finite_stats and result["base_hashes"]["lower_base_unchanged"] and result["base_hashes"]["upper_unchanged"] and (args.mode != "smoke" or grad_nonzero) else "FAIL"
                result["training_started"] = args.mode == "train"
                if result["status"] == "PASS":
                    result["checkpoint"] = save_checkpoint(algo, root, args.label, {
                        "provenance": "S2K_OFFICIAL_FROZEN_BASE_RESIDUAL", "official_onnx_sha256": ONNX_SHA,
                        "official_lower_actor": str(ART / "lower_actor_recovered.pt"), "official_upper_actor": str(ART / "upper_actor_recovered.pt"),
                        "beta": float(beta), "box": False, "contact": False, "force": False,
                        "command": [0.3, 0.0, 0.0], "walking_flag": 1, "upper_reference": "S2K fixed symmetric task-space DLS, smooth/rate-limited",
                        "lower_action": "clip(a_FALCON + beta*tanh(delta_aL),[-1,1])", "upper_action": "frozen recovered FALCON",
                        "lower_actor_lr": 1.0e-5, "upper_actor_lr": 0.0, "critic_lr": 1.0e-4,
                        "cap_contract": str(root / "S2K_RESIDUAL_CAP_CONTRACT.json"),
                    })
                dump(stage / "iteration_stats.json", {"stats": algo.stage_a_iteration_stats})
        dump(stage / "worker_result.json", result)
        print(json.dumps(clean(result), indent=2), flush=True)
        os._exit(0 if result.get("status") == "PASS" else 1)
    except Exception as exc:
        result.update({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()})
        dump(stage / "worker_result.json", result)
        print(json.dumps(clean(result), indent=2), flush=True)
        raise
    finally:
        try:
            if app is not None:
                app.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
