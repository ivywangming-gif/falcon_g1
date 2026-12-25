#!/usr/bin/env python3
"""S2L broad upper-pose lower-robustness worker."""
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


def clean(v):
    try:
        import torch
        if isinstance(v, torch.Tensor): return clean(v.detach().cpu().tolist())
    except Exception: pass
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, dict): return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)): return float(v) if np.isfinite(v) else None
    if isinstance(v, (int, np.integer)): return int(v)
    return v if isinstance(v, (str, bool)) or v is None else str(v)


def dump(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def module_hash(module):
    h = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        t = value.detach().contiguous().cpu()
        h.update(name.encode()); h.update(str(t.dtype).encode()); h.update(str(tuple(t.shape)).encode()); h.update(t.numpy().tobytes())
    return h.hexdigest()


def module_l2(a, b):
    import torch
    vals = []
    for name, x in a.state_dict().items():
        vals.append(torch.sum(torch.square(x.detach().cpu() - b[name].detach().cpu())))
    return float(torch.sqrt(torch.stack(vals).sum()).item()) if vals else 0.0


def file_sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""): h.update(block)
    return h.hexdigest()


def actor_payload(path, key, dim):
    import torch
    p = torch.load(path, map_location="cpu", weights_only=False)
    if p.get("official_onnx_sha256") != ONNX_SHA or p.get("body_key") != key or int(p.get("action_dim", -1)) != dim:
        raise RuntimeError("S2L_OFFICIAL_ACTOR_PROVENANCE_MISMATCH")
    if int(p.get("actor_observation_dim", -1)) != 575 or p.get("critic_present") or p.get("optimizer_present"):
        raise RuntimeError("S2L_RECOVERED_ACTOR_METADATA_INVALID")
    return p


def build_config(num_envs, iterations, rho, canary_kind):
    import hydra
    from omegaconf import OmegaConf
    from humanoidverse.utils.helpers import pre_process_config
    try: OmegaConf.register_new_resolver("len", lambda value: len(value), replace=True)
    except TypeError: pass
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
    load_postures()
    OmegaConf.update(cfg, "env._target_", "falcon_g1.s2l_backend.S2LBroadUpperPoseTask", force_add=True)
    OmegaConf.update(cfg, "algo._target_", "falcon_g1.s2l_backend.S2LLowerRobustPPO", force_add=True)
    for key, value in {
        "apply_force_in_physics_step": False, "random_force_prob": 0.0,
        "max_force_estimation": False, "update_apply_force_phase": False,
        "residual_upper_body_action": True, "fix_upper_body_prob": 0.0,
    }.items(): OmegaConf.update(cfg, f"env.config.{key}", value, force_add=True)
    OmegaConf.update(cfg, "env.config.stage_a.mode", "POSTURE", force_add=True)
    dummy = {name: {"upper14": [0.0] * 14, "waist_pitch_rad": 0.0} for name in ("Z074_BETA08", "Z074_BETA06", "Z072_BETA08")}
    OmegaConf.update(cfg, "env.config.stage_a.postures", dummy, force_add=True)
    OmegaConf.update(cfg, "env.config.stage_a.anchor_total", 0.30, force_add=True)
    OmegaConf.update(cfg, "env.config.stage_a.physical_palm_aux_enabled", False, force_add=True)
    OmegaConf.update(cfg, "env.config.stage_a.s2l", {
        "rho_max": float(rho), "transition_s": 1.5,
        "joint_rate_rad_s": 2.0, "joint_acc_rad_s2": 12.0,
        "canary_kind": str(canary_kind),
    }, force_add=True)
    # Official locomotion/stability/smoothness/safety rewards are untouched.
    OmegaConf.update(cfg, "domain_rand.push_robots", False, force_add=True)
    for n in ("randomize_pd_gain", "randomize_friction", "randomize_link_mass", "randomize_base_mass", "randomize_base_com", "randomize_torque_rfi", "randomize_rfi_lim", "randomize_ctrl_delay"):
        OmegaConf.update(cfg, f"domain_rand.{n}", False, force_add=True)
    OmegaConf.update(cfg, "rewards.force_scale_curriculum", False, force_add=True)
    OmegaConf.update(cfg, "rewards.only_positive_rewards", False, force_add=True)
    OmegaConf.update(cfg, "algo.config.num_learning_iterations", int(iterations), force_add=True)
    OmegaConf.update(cfg, "algo.config.save_interval", 10000000, force_add=True)
    OmegaConf.update(cfg, "algo.config.schedule", "fixed", force_add=True)
    OmegaConf.update(cfg, "algo.config.actor_learning_rate", 1e-5, force_add=True)
    OmegaConf.update(cfg, "algo.config.critic_learning_rate", 1e-4, force_add=True)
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
    vx, done_trace = [], []
    for _ in range(steps):
        with torch.no_grad(): action = algo.act_inference(obs["actor_obs"])
        obs, _, done, _ = env.step({"actions": action})
        vx.append(float(env.base_lin_vel[:, 0].mean().item()))
        done_trace.append(bool(done.any().item()))
        if done_trace[-1]: break
    tail = max(1, int(round(2.0 / float(env.dt))))
    m = env.s2l_canary_metrics()
    m.update({"steps": len(vx), "root_vx_mean_mps": float(np.mean(vx)) if vx else 0.0,
              "root_vx_last2s_mps": float(np.mean(vx[-tail:])) if vx else 0.0,
              "fall": bool(any(done_trace)), "terminated_steps": int(sum(done_trace))})
    kind = env.s2l_canary_kind
    if kind == "push":
        m["pass"] = bool(not m["fall"] and 0.24 <= m["root_vx_last2s_mps"] <= 0.36
                         and m["push_palm_normal_error_deg"] <= 15.0
                         and m["push_virtual_clearance_m"] >= .03)
    else:
        m["pass"] = bool(not m["fall"] and 0.24 <= m["root_vx_last2s_mps"] <= 0.36
                         and np.isfinite(m["q_target_tracking_error_rad"]))
    return m


def save_checkpoint(algo, root, label, metadata):
    path = root / "checkpoints" / f"{label}_iter{int(algo.current_learning_iteration):04d}.pt"; path.parent.mkdir(parents=True, exist_ok=True)
    algo.save(str(path), infos={"provenance": "S2L_OFFICIAL_LOWER_BROAD_UPPER_ROBUST"})
    payload = dict(metadata); payload.update({"checkpoint": str(path), "sha256": file_sha(path), "saved_unix_s": time.time()})
    dump(path.with_suffix(path.suffix + ".json"), payload); return payload


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True); ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=("smoke", "train", "canary"), required=True)
    ap.add_argument("--num-envs", type=int, required=True); ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--rho", type=float, default=.1); ap.add_argument("--canary-kind", default="train")
    ap.add_argument("--resume", type=Path, default=None); ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    root = args.run_root.resolve(); stage = root / "training" / args.label; stage.mkdir(parents=True, exist_ok=True)
    result = {"status": "FAIL", "mode": args.mode, "label": args.label, "rho": args.rho, "canary_kind": args.canary_kind, "num_envs": args.num_envs, "training_started": False}
    app = env = algo = None
    try:
        import torch
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]
        from isaaclab.app import AppLauncher
        lp = argparse.ArgumentParser(add_help=False); AppLauncher.add_app_launcher_args(lp); la, _ = lp.parse_known_args([])
        la.num_envs = args.num_envs; la.headless = True; la.seed = args.seed; app = AppLauncher(la).app
        import falcon_g1.stage_a_isaacsim_runtime  # noqa: F401
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        cfg = build_config(args.num_envs, args.iterations, args.rho, args.canary_kind)
        OmegaConf.save(cfg, stage / "resolved_config.yaml", resolve=True); os.chdir(FALCON)
        env = instantiate(config=cfg.env, device="cuda:0")
        algo = instantiate(device="cuda:0", env=env, config=cfg.algo, log_dir=str(stage))
        from falcon_g1.s2l_backend import S2LBroadUpperPoseTask, S2LLowerRobustPPO
        if not isinstance(env, S2LBroadUpperPoseTask) or not isinstance(algo, S2LLowerRobustPPO): raise RuntimeError("S2L_TARGET_MISMATCH")
        algo.setup(); lower_meta, upper_meta = load_official(algo)
        official_hash = module_hash(algo.actors["lower_body"]); official_state = {k: v.detach().cpu().clone() for k, v in algo.actors["lower_body"].state_dict().items()}
        algo.install_s2l_lower(algo.actors["lower_body"], anchor_lambda=.10)
        if args.resume is not None:
            resume = args.resume.resolve(); side = resume.with_suffix(resume.suffix + ".json")
            if not resume.is_file() or not side.is_file() or json.loads(side.read_text()).get("provenance") != "S2L_OFFICIAL_LOWER_BROAD_UPPER_ROBUST": raise RuntimeError("S2L_RESUME_PROVENANCE_MISMATCH")
            algo.load(str(resume))
        if args.mode == "canary":
            result["canary"] = canary(env, algo); result["status"] = "PASS"
        else:
            complete = algo.learn_bounded(args.iterations, 1e30)
            stats = algo.stage_a_iteration_stats[-args.iterations:]
            finite = bool(stats) and all(all(bool(v) for v in s.get("finite", {}).values()) for s in stats)
            lower_after = module_hash(algo.actors["lower_body"]); delta = module_l2(algo.actors["lower_body"], official_state)
            result["training"] = {"updates_completed": len(stats), "complete": bool(complete), "finite": finite,
                                   "lower_policy_delta_l2": delta, "lower_hash_after": lower_after,
                                   "upper_actor_is_zero": True, "upper_actor_updates": False,
                                   "lower_grad_norm": [s.get("grad_norm", {}).get("lower_body", {}) for s in stats], "stats": stats}
            grad_ok = any(float(x.get("actor", 0.0)) > 0 and np.isfinite(float(x.get("actor", 0.0))) for x in result["training"]["lower_grad_norm"])
            result["status"] = "PASS" if complete and len(stats) == args.iterations and finite and (args.mode != "smoke" or grad_ok) else "FAIL"
            result["training_started"] = args.mode == "train"
            if result["status"] == "PASS":
                result["checkpoint"] = save_checkpoint(algo, root, args.label, {
                    "provenance": "S2L_OFFICIAL_LOWER_BROAD_UPPER_ROBUST", "official_onnx_sha256": ONNX_SHA,
                    "official_lower_hash_before": official_hash, "official_lower_actor": str(ART / "lower_actor_recovered.pt"),
                    "upper_neural_actor": "not used; deterministic zero residual", "rho": args.rho,
                    "command": [0.3, 0.0, 0.0], "walking_flag": 1, "box": False, "contact": False, "force": False,
                    "lower_actor_lr": 1e-5, "upper_actor_lr": 0.0, "critic_lr": 1e-4,
                    "nominal_only_kl_anchor": .10, "transition_s": 1.5,
                })
            dump(stage / "iteration_stats.json", {"stats": algo.stage_a_iteration_stats})
        dump(stage / "worker_result.json", result); print(json.dumps(clean(result), indent=2), flush=True); os._exit(0 if result.get("status") == "PASS" else 1)
    except Exception as exc:
        result.update({"error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}); dump(stage / "worker_result.json", result); print(json.dumps(clean(result), indent=2), flush=True); raise
    finally:
        try:
            if app is not None: app.close()
        except Exception: pass


if __name__ == "__main__": main()
