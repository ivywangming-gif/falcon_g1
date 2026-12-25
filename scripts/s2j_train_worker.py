#!/usr/bin/env python3
"""S2J dual-agent task-space push-pose pretraining worker."""
from __future__ import annotations
import argparse, json, os, sys, time, traceback, hashlib
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ART = Path("/root/autodl-tmp/robotics/runs/stage_a_falcon_onnx_bootstrap_and_isaaclab_finetune_20260809_074657/artifacts")
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
PHYSICAL_TEMPLATE = Path("/root/autodl-tmp/robotics/runs/s2h_y_fixed_symmetric_contact_gate_20260823_000000/FIXED_CONTACT_TEMPLATE.json")

def clean(v):
    try:
        import torch
        if isinstance(v, torch.Tensor): return clean(v.detach().cpu().tolist())
    except Exception: pass
    if isinstance(v, np.ndarray): return clean(v.tolist())
    if isinstance(v, dict): return {str(k): clean(x) for k,x in v.items()}
    if isinstance(v, (list, tuple)): return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)): return float(v) if np.isfinite(v) else None
    if isinstance(v, (int, np.integer)): return int(v)
    return v if isinstance(v, (str, bool)) or v is None else str(v)

def write_json(path, payload):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)

def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def flat(module):
    import torch
    return torch.cat([p.detach().flatten().cpu() for p in module.parameters()])

def delta(before, module):
    import torch
    return float(torch.linalg.vector_norm(flat(module) - before).item())

def finite(module):
    import torch
    return all(bool(torch.isfinite(p).all().item()) for p in module.parameters())

def actor_payload(path, key, dim):
    import torch
    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"official_onnx_sha256", "body_key", "action_dim", "actor_observation_dim", "actor_state_dict", "critic_present", "optimizer_present"}
    if not required.issubset(payload): raise RuntimeError("S2J_RECOVERED_ACTOR_METADATA_INCOMPLETE")
    if payload["official_onnx_sha256"] != OFFICIAL_SHA or payload["body_key"] != key or int(payload["action_dim"]) != dim:
        raise RuntimeError("S2J_OFFICIAL_ACTOR_PROVENANCE_MISMATCH")
    if int(payload["actor_observation_dim"]) != 575 or payload["critic_present"] or payload["optimizer_present"]:
        raise RuntimeError("S2J_ACTOR_NOT_RECOVERED_OFFICIAL")
    return payload

def load_template():
    if not PHYSICAL_TEMPLATE.is_file():
        raise RuntimeError("S2J_FIXED_TEMPLATE_MISSING")
    t = json.loads(PHYSICAL_TEMPLATE.read_text())
    return {
        "position": [0.38, 0.0, -0.054],
        "half_separation": 0.17,
        "normal_world": [1.0, 0.0, 0.0],
        "standoff_m": 0.38,
        "contact_height_m": float(t.get("contact_height_m", 0.6146)),
        "source": str(PHYSICAL_TEMPLATE),
        "sha256": sha256(PHYSICAL_TEMPLATE),
        "static_clearance_m": 0.07624613079838227,
    }

def build_config(num_envs, iterations, rho_max, lower_lr, upper_lr, critic_lr):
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
    template = load_template()
    from stage_a_isaaclab_train_worker import load_postures
    postures, _ = load_postures()
    OmegaConf.update(cfg, "env._target_", "falcon_g1.s2j_backend.S2JDualAgentPushPoseTask", force_add=True)
    OmegaConf.update(cfg, "algo._target_", "falcon_g1.s2j_backend.S2JDualAgentPushPosePPO", force_add=True)
    OmegaConf.update(cfg, "env.config.apply_force_in_physics_step", False, force_add=True)
    OmegaConf.update(cfg, "env.config.random_force_prob", 0.0, force_add=True)
    OmegaConf.update(cfg, "env.config.max_force_estimation", False, force_add=True)
    OmegaConf.update(cfg, "env.config.update_apply_force_phase", False, force_add=True)
    OmegaConf.update(cfg, "env.config.residual_upper_body_action", True, force_add=True)
    OmegaConf.update(cfg, "env.config.fix_upper_body_prob", 0.0, force_add=True)
    OmegaConf.update(cfg, "env.config.stage_a.mode", "POSTURE", force_add=True)
    # StageANoBoxTask validates its legacy bookkeeping targets during init;
    # S2J then replaces the reference path with task-space DLS immediately.
    dummy_postures = {name: {"upper14": [0.0] * 14, "waist_pitch_rad": 0.0} for name in ("Z074_BETA08", "Z074_BETA06", "Z072_BETA08")}
    OmegaConf.update(cfg, "env.config.stage_a.postures", dummy_postures, force_add=True)
    OmegaConf.update(cfg, "env.config.stage_a.anchor_total", 0.30, force_add=True)
    OmegaConf.update(cfg, "env.config.stage_a.physical_palm_aux_enabled", False, force_add=True)
    OmegaConf.update(cfg, "env.config.stage_a.s2j", {
        "rho_max": float(rho_max), "transition_s": 2.0,
        "reference_rate": 0.20, "joint_rate_limit_rad_s": 2.0,
        "joint_acc_limit_rad_s2": 12.0, "lower_kl_lambda": 0.50,
        "virtual_clearance_m": float(template["static_clearance_m"]),
        "push_target_body": template,
    }, force_add=True)
    # Preserve all official lower rewards. Upper is deliberately task-only.
    upper = list(cfg.rewards.reward_groups.upper_body)
    for name in upper:
        OmegaConf.update(cfg, f"rewards.reward_scales.{name}", 0.0, force_add=True)
    custom = [
        ("s2j_palm_position", 4.0),
        ("s2j_palm_normal", 4.0),
        ("s2j_symmetry", 2.0),
        ("s2j_smoothness", 0.10),
        ("s2j_joint_limit", -2.0),
    ]
    for name, scale in custom:
        OmegaConf.update(cfg, f"rewards.reward_scales.{name}", float(scale), force_add=True)
        if name not in cfg.rewards.reward_groups.upper_body:
            cfg.rewards.reward_groups.upper_body.append(name)
    OmegaConf.update(cfg, "domain_rand.push_robots", False, force_add=True)
    for n in ("randomize_pd_gain","randomize_friction","randomize_link_mass","randomize_base_mass","randomize_base_com","randomize_torque_rfi","randomize_rfi_lim","randomize_ctrl_delay"):
        OmegaConf.update(cfg, f"domain_rand.{n}", False, force_add=True)
    OmegaConf.update(cfg, "rewards.force_scale_curriculum", False, force_add=True)
    OmegaConf.update(cfg, "rewards.only_positive_rewards", False, force_add=True)
    OmegaConf.update(cfg, "algo.config.num_learning_iterations", int(iterations), force_add=True)
    OmegaConf.update(cfg, "algo.config.save_interval", 10000000, force_add=True)
    OmegaConf.update(cfg, "algo.config.schedule", "fixed", force_add=True)
    OmegaConf.update(cfg, "algo.config.actor_learning_rate", float(lower_lr), force_add=True)
    OmegaConf.update(cfg, "algo.config.critic_learning_rate", float(critic_lr), force_add=True)
    pre_process_config(cfg)
    return cfg

def save_checkpoint(algo, path, metadata):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    algo.save(str(path), infos={"provenance": "S2J_OFFICIAL_ACTOR_BOOTSTRAP"})
    side = dict(metadata)
    side.update({"checkpoint": str(path), "sha256": sha256(path),
                 "actor_delta_models": {k: finite(v) for k,v in algo.actors.items()},
                 "saved_unix_s": time.time()})
    write_json(path.with_suffix(path.suffix + ".json"), side)
    return side

def canary(env, algo, seconds=3.0):
    import torch
    obs = env.reset_all()
    steps = int(round(seconds / float(env.dt)))
    vx, pe, ne, se, done_trace = [], [], [], [], []
    for _ in range(steps):
        with torch.no_grad(): action = algo.act_inference(obs["actor_obs"])
        obs, _, done, _ = env.step({"actions": action})
        vx.append(float(env.base_lin_vel[:, 0].mean().item()))
        pe.append(float(env.s2j_last_errors["position"].mean().item()))
        ne.append(float(torch.rad2deg(env.s2j_last_errors["normal"]).mean().item()))
        se.append(float(env.s2j_last_errors["symmetry"].mean().item()))
        done_trace.append(bool(done.any().item()))
        if done_trace[-1]: break
    tail = max(1, int(round(2.0 / float(env.dt))))
    metrics = env.s2j_canary_metrics()
    metrics.update({
        "steps": len(vx), "root_vx_last2s_mps": float(np.mean(vx[-tail:])),
        "root_vx_mean_mps": float(np.mean(vx)), "palm_position_error_mean_m": float(np.mean(pe)),
        "palm_normal_error_mean_deg": float(np.mean(ne)), "symmetry_error_mean_m": float(np.mean(se)),
        "fall": bool(any(done_trace)), "continuous": bool(not any(done_trace) and 0.24 <= float(np.mean(vx[-tail:])) <= 0.36 and float(np.mean(pe[-tail:])) <= .05 and float(np.mean(ne[-tail:])) <= 10.0 and metrics["virtual_nonpalm_clearance_m"] >= .03),
    })
    return metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--mode", choices=("smoke","train","canary"), required=True)
    ap.add_argument("--num-envs", type=int, required=True)
    ap.add_argument("--iterations", type=int, default=2)
    ap.add_argument("--rho-max", type=float, default=.1)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lower-lr", type=float, default=1e-5)
    ap.add_argument("--upper-lr", type=float, default=5e-5)
    ap.add_argument("--critic-lr", type=float, default=1e-4)
    ap.add_argument("--deadline-epoch", type=float, default=1e30)
    args = ap.parse_args()
    root = args.run_root.resolve(); stage = root / "training" / args.label; stage.mkdir(parents=True, exist_ok=True)
    result = {"status":"FAIL","label":args.label,"mode":args.mode,"num_envs":args.num_envs,"rho_max":args.rho_max,"training_started":False}
    env = algo = app = None
    try:
        import torch
        torch.manual_seed(args.seed); np.random.seed(args.seed)
        sys.path[:0] = [str(REPO/"src"), str(REPO/"scripts"), str(FALCON)]
        from isaaclab.app import AppLauncher
        p = argparse.ArgumentParser(add_help=False); AppLauncher.add_app_launcher_args(p)
        app_args,_ = p.parse_known_args([]); app_args.num_envs=args.num_envs; app_args.headless=True; app_args.seed=args.seed
        app = AppLauncher(app_args).app
        import falcon_g1.stage_a_isaacsim_runtime  # noqa
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from falcon_g1.s2j_backend import S2JDualAgentPushPoseTask, S2JDualAgentPushPosePPO
        cfg = build_config(args.num_envs, args.iterations, args.rho_max, args.lower_lr, args.upper_lr, args.critic_lr)
        OmegaConf.save(cfg, stage/"resolved_config.yaml", resolve=True)
        os.chdir(FALCON)
        env = instantiate(config=cfg.env, device="cuda:0")
        algo = instantiate(device="cuda:0", env=env, config=cfg.algo, log_dir=str(stage))
        if not isinstance(env, S2JDualAgentPushPoseTask) or not isinstance(algo, S2JDualAgentPushPosePPO):
            raise RuntimeError("S2J_TARGET_INSTANTIATION_MISMATCH")
        algo.setup()
        lower = actor_payload(ART/"lower_actor_recovered.pt","lower_body",15)
        upper = actor_payload(ART/"upper_actor_recovered.pt","upper_body",14)
        algo.actors["lower_body"].load_state_dict(lower["actor_state_dict"], strict=True)
        algo.actors["upper_body"].load_state_dict(upper["actor_state_dict"], strict=True)
        algo.install_s2j_lower_kl_anchor()
        if args.resume:
            resume = Path(args.resume).resolve()
            side = resume.with_suffix(resume.suffix+".json")
            if not resume.is_file() or not side.is_file(): raise RuntimeError("S2J_RESUME_PROVENANCE_MISSING")
            algo.load(str(resume))
        algo.set_stage_a_learning_rates(args.lower_lr, args.upper_lr, args.critic_lr)
        algo.set_actor_branch_updates_enabled(True, True)
        if args.mode == "canary":
            metrics = canary(env, algo)
            write_json(stage/"canary.json", metrics)
            result.update({"status":"PASS","canary":metrics})
        else:
            initial = {k: flat(v) for k,v in algo.actors.items()}
            if args.mode == "smoke":
                complete = algo.learn_bounded(args.iterations, args.deadline_epoch)
                stats = algo.stage_a_iteration_stats[-args.iterations:]
                finite_stats = all(all(bool(v) for v in s.get("finite",{}).values()) for s in stats)
                result["smoke"] = {"updates_completed": len(stats), "completed": bool(complete), "finite_stats": finite_stats,
                    "lower_policy_delta": delta(initial["lower_body"], algo.actors["lower_body"]),
                    "upper_policy_delta": delta(initial["upper_body"], algo.actors["upper_body"]),
                    "lower_grad_norm": [s.get("grad_norm",{}).get("lower_body",{}) for s in stats],
                    "upper_grad_norm": [s.get("grad_norm",{}).get("upper_body",{}) for s in stats]}
                result["smoke"]["status"] = "PASS" if complete and len(stats)==args.iterations and finite_stats and result["smoke"]["lower_policy_delta"]>0 and result["smoke"]["upper_policy_delta"]>0 else "FAIL"
                if result["smoke"]["status"] != "PASS": raise RuntimeError("S2J_SMOKE_GATE_FAILED")
            else:
                complete = algo.learn_bounded(args.iterations, args.deadline_epoch)
                result["training_started"] = True
            metadata = {"provenance":"S2J_OFFICIAL_ACTOR_BOOTSTRAP","official_onnx_sha256":OFFICIAL_SHA,"official_onnx":str(FALCON/"sim2real/models/falcon/g1_29dof.onnx"),"command":[.3,0,0],"walking_flag":1,"box":False,"contact":False,"force":False,"lower_lr":args.lower_lr,"upper_lr":args.upper_lr,"critic_lr":args.critic_lr,"rho_max":args.rho_max,"upper_reference":"task-space position+normal DLS, rate-limited","lower_kl_lambda":env.s2j_lower_kl_lambda}
            ck = save_checkpoint(algo, root/"checkpoints"/f"{args.label}_iter{algo.current_learning_iteration:04d}.pt", metadata)
            write_json(stage/"iteration_stats.json", {"stats":algo.stage_a_iteration_stats})
            result.update({"status":"PASS","iterations_completed":int(algo.current_learning_iteration),"checkpoint":ck,"finite_models":{k:finite(v) for k,v in algo.actors.items()}})
        write_json(stage/"worker_result.json", result)
        # Isaac Kit shutdown can block after a successful bounded worker.  The
        # result/checkpoint are durable, so exit immediately and let the next
        # campaign child own a fresh Kit process.
        print(json.dumps(clean(result), indent=2), flush=True)
        os._exit(0 if result.get("status") == "PASS" else 1)
    except Exception as exc:
        result.update({"error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc()})
        write_json(stage/"worker_result.json", result)
        print(json.dumps(clean(result), indent=2), flush=True)
        raise
    finally:
        try:
            if app is not None: app.close()
        except Exception: pass
    print(json.dumps(clean(result), indent=2), flush=True)

if __name__ == "__main__":
    main()
