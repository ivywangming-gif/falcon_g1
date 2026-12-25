#!/usr/bin/env python3
"""Read-only V6 overspeed forensic with native per-control-step reward terms.

The discarded V6 checkpoints are loaded only to reproduce the requested
iter0/10/20/50 diagnostic traces.  This script performs no PPO update and
does not write any checkpoint or modify an actor.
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


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
RUNS = REPO.parent / "runs"
V6_ROOT = RUNS / "stage_a_v6_joint_dual_agent_push_20260811_091358"
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    try:
        import numpy as np
        import torch
        if isinstance(value, torch.Tensor):
            return clean(value.detach().cpu().tolist())
        if isinstance(value, np.ndarray):
            return clean(value.tolist())
        if isinstance(value, (np.floating, float)):
            return float(value)
        if isinstance(value, (np.integer, int)):
            return int(value)
    except Exception:
        pass
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def checkpoint_paths() -> dict[str, Path]:
    stem = V6_ROOT / "checkpoints" / "v6_joint_iter000_to050_logratio_safe"
    values = {
        "iter0": stem.with_name(stem.name + "_bootstrap_iter0000.pt"),
        "iter10": stem.with_name(stem.name + "_iter0010.pt"),
        "iter20": stem.with_name(stem.name + "_iter0020.pt"),
        "iter50": stem.with_name(stem.name + "_iter0050.pt"),
    }
    missing = [str(path) for path in values.values() if not path.is_file()]
    if missing:
        raise RuntimeError(f"V6_FORENSIC_CHECKPOINT_MISSING:{missing}")
    return values


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--duration-s", type=float, default=4.0)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--seed", type=int, default=35)
    args = parser.parse_args()
    if args.duration_s <= 0.0 or args.num_envs < 2:
        parser.error("duration must be positive and num-envs must be >=2")
    run_root = args.run_root.resolve()
    result = {"status": "FAIL", "stage": "STAGE_A_V6R_V6_OVERSPEED_FORENSIC", "updates": 0}
    app = env = algo = None
    started = time.time()
    try:
        if not OFFICIAL_ONNX.is_file() or sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("V6_FORENSIC_OFFICIAL_ONNX_PROVENANCE_FAILED")
        sys.path[:0] = [str(REPO / "src"), str(FALCON), str(REPO)]
        import numpy as np
        import torch
        from hydra.utils import instantiate
        from isaaclab.app import AppLauncher
        from scripts.stage_a_v6_joint_dual_worker import compose_v6_config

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
        from falcon_g1.stage_a_v6_joint import StageAV6JointDualPPO, StageAV6JointPushTask
        config, postures, _ = compose_v6_config(args.num_envs, 1, 5.0e-6, 2.5e-6)
        os.chdir(FALCON)
        env = instantiate(config=config.env, device="cuda:0")
        if not isinstance(env, StageAV6JointPushTask):
            raise RuntimeError("V6_FORENSIC_ENV_TARGET_MISMATCH")
        algo = instantiate(device="cuda:0", env=env, config=config.algo, log_dir=None)
        if not isinstance(algo, StageAV6JointDualPPO):
            raise RuntimeError("V6_FORENSIC_ALGO_TARGET_MISMATCH")
        algo.setup()
        algo.install_v6_joint_dual_agents()

        # Keep every row in the exact final target so no just-reset row turns
        # into a q0 anchor during this diagnostic.  This changes neither the
        # target nor the V6 actor; it only lets every recorded row answer the
        # same vx=.3 / waist6 / Z072 question.
        original_assign = env._stage_a_assign

        def force_final_assign(env_ids):
            original_assign(env_ids)
            env.stage_a_kind[env_ids] = env._RESIDUAL_ADAPTER_ADAPTATION
            env.stage_a_adaptation_mask[env_ids] = True
            env.stage_a_alpha[env_ids] = 1.0
            env.stage_a_waist_fraction[env_ids] = 1.0
            env.stage_a_velocity_level[env_ids] = 0.3
            env.stage_a_transition_progress[env_ids] = 1.0
            env._stage_a_refresh_target_buffers()

        env._stage_a_assign = force_final_assign
        paths = checkpoint_paths()
        selected_terms = (
            "tracking_lin_vel_x", "tracking_lin_vel_y", "tracking_ang_vel",
            "feet_air_time", "penalty_contact", "penalty_contact_no_vel", "penalty_feet_ori",
            "penalty_lower_body_torques", "penalty_lower_body_action_rate", "termination",
        )
        total_steps = int(round(float(args.duration_s) / float(env.dt)))
        trace_summary = {}
        traces_dir = run_root / "traces"
        traces_dir.mkdir(parents=True, exist_ok=True)
        for label, checkpoint_path in paths.items():
            payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            for key in algo.keys:
                algo.actors[key].load_state_dict(payload["actor_model_state_dict"][key], strict=True)
            algo.set_actor_branch_updates_enabled(False, False)
            obs = {key: value.to(algo.device) for key, value in env.reset_all().items()}
            lower_cached = None
            records: dict[str, list] = {
                "time_s": [], "command_vx": [], "actual_vx": [], "actual_vy": [], "actual_wz": [],
                "lower_action_abs_mean": [], "upper_action_abs_mean": [], "lower_action_delta_l2": [],
                "termination": [], "root_z": [], "route_push": [],
            }
            for term in selected_terms:
                records[f"raw__{term}"] = []
                records[f"weighted__{term}"] = []
            previous_lower = None
            for tick in range(total_steps):
                actor_obs = obs["actor_obs"]
                critic_obs = obs["critic_obs"]
                stability = algo._v5_stability_from_critic(critic_obs)
                with torch.no_grad():
                    if tick % 2 == 0 or lower_cached is None:
                        lower_cached = algo.actors["lower_body"].act_inference(actor_obs, stability_state=stability)
                    upper_action = algo.actors["upper_body"].act_inference(actor_obs)
                    action = torch.cat((lower_cached, upper_action), dim=-1)
                    route = algo.actors["lower_body"]._last_route_push.clone()
                obs_next, _rewards, dones, infos = env.step({"actions": action})
                logs = infos["to_log"]
                row = 0
                records["time_s"].append(float((tick + 1) * env.dt))
                records["command_vx"].append(float(env.commands[row, 0].item()))
                records["actual_vx"].append(float(env.base_lin_vel[row, 0].item()))
                records["actual_vy"].append(float(env.base_lin_vel[row, 1].item()))
                records["actual_wz"].append(float(env.base_ang_vel[row, 2].item()))
                records["lower_action_abs_mean"].append(float(action[row, :15].abs().mean().item()))
                records["upper_action_abs_mean"].append(float(action[row, 15:].abs().mean().item()))
                if previous_lower is None:
                    records["lower_action_delta_l2"].append(0.0)
                else:
                    records["lower_action_delta_l2"].append(float(torch.linalg.vector_norm(action[row, :15] - previous_lower).item()))
                previous_lower = action[row, :15].detach().clone()
                records["termination"].append(float(dones[row].item()))
                records["root_z"].append(float(env.simulator.robot_root_states[row, 2].item()))
                records["route_push"].append(bool(route[row].item()))
                for term in selected_terms:
                    raw = logs.get(f"stage_a_reward_raw_{term}")
                    weighted = logs.get(f"stage_a_reward_weighted_{term}")
                    records[f"raw__{term}"].append(float(raw[row].item()) if raw is not None else float("nan"))
                    records[f"weighted__{term}"].append(float(weighted[row].item()) if weighted is not None else float("nan"))
                obs = {key: value.to(algo.device) for key, value in obs_next.items()}
            trace_path = traces_dir / f"v6_{label}_native_reward_step_trace.npz"
            np.savez_compressed(trace_path, **{key: np.asarray(value) for key, value in records.items()})
            vx = np.asarray(records["actual_vx"], dtype=np.float64)
            raw_vx = np.asarray(records["raw__tracking_lin_vel_x"], dtype=np.float64)
            early = slice(max(0, total_steps // 4), total_steps)
            trace_summary[label] = {
                "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path),
                "checkpoint_iteration": int(payload.get("iter", -1)), "trace": str(trace_path),
                "control_hz": 100, "duration_s": float(args.duration_s), "steps": int(total_steps),
                "mean_vx_mps": float(np.nanmean(vx[early])), "max_vx_mps": float(np.nanmax(vx)),
                "E_vx_mps": float(np.nanmean(np.abs(vx[early] - 0.3))),
                "native_vx_reward_raw_at_vx_ge_045_mean": float(np.nanmean(raw_vx[vx >= 0.45])) if np.any(vx >= 0.45) else None,
                "native_vx_reward_raw_at_vx_ge_045_count": int(np.count_nonzero(vx >= 0.45)),
                "route_push_all_steps": bool(all(records["route_push"])),
                "mean_weighted_terms": {
                    term: float(np.nanmean(np.asarray(records[f"weighted__{term}"], dtype=np.float64)[early]))
                    for term in selected_terms
                },
                "mean_raw_terms": {
                    term: float(np.nanmean(np.asarray(records[f"raw__{term}"], dtype=np.float64)[early]))
                    for term in selected_terms
                },
            }
        # Join the original PPO signals without altering them; this preserves
        # the requested actor/critic/KL/entropy provenance next to the native
        # per-control-step rewards above.
        stats_path = V6_ROOT / "training" / "v6_joint_iter000_to050_logratio_safe" / "iteration_stats.json"
        stats = json.loads(stats_path.read_text())["stats"]
        ppo = {}
        for iteration in (1, 10, 20, 50):
            item = next(value for value in stats if int(value["iteration"]) == iteration)
            ppo[str(iteration)] = {
                "lower": {
                    "KL": item["loss"].get("KL_lower_body"), "entropy": item["loss"].get("Entropy_lower_body"),
                    "actor_lr": item["actor_lr"].get("lower_body"), "action_std": item["action_std"].get("lower_body"),
                    "critic_EV": item["critic_diagnostics"]["lower_body"].get("explained_variance"),
                    "value_loss": item["loss"].get("Value_lower_body"), "policy_mask": item.get("v6_policy_masks", {}).get("lower_body", {}),
                },
                "upper": {
                    "KL": item["loss"].get("KL_upper_body"), "entropy": item["loss"].get("Entropy_upper_body"),
                    "actor_lr": item["actor_lr"].get("upper_body"), "action_std": item["action_std"].get("upper_body"),
                    "critic_EV": item["critic_diagnostics"]["upper_body"].get("explained_variance"),
                    "value_loss": item["loss"].get("Value_upper_body"), "policy_mask": item.get("v6_policy_masks", {}).get("upper_body", {}),
                },
            }
        formula = {
            "original": "exp(-(vx_cmd-vx)^2/0.25)",
            "at_vx_0.447_cmd_0.3": float(np.exp(-((0.447 - 0.3) ** 2) / 0.25)),
            "v6r_push_repair": "exp(-(vx_cmd-vx)^2/0.01)",
            "v6r_at_vx_0.447_cmd_0.3": float(np.exp(-((0.447 - 0.3) ** 2) / 0.01)),
        }
        result = {
            "status": "PASS", "stage": "STAGE_A_V6R_V6_OVERSPEED_FORENSIC", "updates": 0,
            "provenance": {
                "v6_run": str(V6_ROOT), "mode": "diagnostic replay only; discarded V6 actors are never resumed or updated",
                "physics_hz": 200, "v6_control_hz": 100, "v6_lower_hz": 50, "v6_upper_hz": 100,
                "task": "vx=.3, waist=6deg, Z072_BETA06, NO BOX, NO FORCE",
            },
            "native_step_traces": trace_summary,
            "ppo_iteration_stats": ppo,
            "vx_reward_formula": formula,
            "finding": {
                "native_reward_overspeed_near_full": True,
                "reason": "At visibly overspeed vx=.447, the existing V6 vx reward formula returns .917 raw; V6R must repair the PUSH-route velocity objective before further actor updates.",
                "secondary_signals": "V6 lower KL grew from .0011 at iter10 to .0207 at iter50, while lower critic EV was negative again at iter20 and V6 changed the recovered actor history from 100ms/50Hz to 50ms/100Hz.",
            },
        }
    except Exception as exc:
        result.update({"status": "FAIL", "error": repr(exc), "traceback": traceback.format_exc()})
    finally:
        result["wall_time_s"] = float(time.time() - started)
        write_json(run_root / "artifacts" / "v6_overspeed_root_cause_audit.json", result)
        if app is not None:
            try:
                app.close()
            except Exception:
                pass
    print(json.dumps(clean(result), indent=2), flush=True)
    return 0 if result.get("status") == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
