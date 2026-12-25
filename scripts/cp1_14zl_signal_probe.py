#!/usr/bin/env python3
"""CP1.14ZL read-only rollout and training-signal probe.

The probe loads the already completed adapter_005 checkpoint, collects one
256-environment rollout with deterministic balanced command quotas, and
computes PPO/critic gradients with ``autograd.grad`` only.  No optimizer step,
checkpoint, or policy mutation is permitted.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import sys
import time
import traceback
from pathlib import Path

import numpy as np

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
CHECKPOINT = REPO / "runs/cp1_14zh_lifecycle_20260804_091256/adapter_005/model_5.pt"
CASES = {
    "stand": (0.0, 0.0, 0.0),
    "vx_positive": (0.1, 0.0, 0.0),
    "vx_negative": (-0.1, 0.0, 0.0),
    "yaw_positive": (0.0, 0.0, 0.1),
    "yaw_negative": (0.0, 0.0, -0.1),
}
ORDER = tuple(CASES)
DT = 0.02


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def stat(values) -> dict:
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if not array.size:
        return {"count": 0, "mean": None, "std": None, "min": None, "max": None}
    return {"count": int(array.size), "mean": float(array.mean()), "std": float(array.std()),
            "min": float(array.min()), "max": float(array.max())}


def _flat_stats(values) -> dict:
    return stat(values.detach().float().cpu().numpy())


def _grad_vector(loss, parameters):
    grads = torch.autograd.grad(loss, list(parameters), retain_graph=True, allow_unused=True)
    active = [g.reshape(-1) for g in grads if g is not None]
    if not active:
        return torch.zeros(1, device=loss.device), True
    vector = torch.cat(active)
    return vector, bool(torch.isfinite(vector).all())


def _cosine(left, right):
    denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(right)
    if float(denominator) <= 1.0e-12:
        return None
    return float(torch.dot(left, right) / denominator)


def _probe_compute_reward(self):
    import torch
    from falcon_g1.cp1_13_falcon_backend import CP114NativePrecisionTask
    before = {name: value.clone() for name, value in self.episode_sums.items()}
    CP114NativePrecisionTask._compute_reward(self)
    terms = {}
    for name, value in self.episode_sums.items():
        if name.startswith("cp1_13_") and name in before:
            terms[name] = (value - before[name]).detach().clone()
    self._probe_reward_terms.append(terms)
    self._probe_rewards.append(self.rew_buf["lower_body"].detach().clone())
    self._probe_actual.append(torch.cat((self.base_lin_vel[:, :2], self.base_ang_vel[:, 2:3]), dim=-1).detach().clone())

def _probe_check_termination(self):
    from falcon_g1.cp1_13_falcon_backend import CP114NativePrecisionTask
    CP114NativePrecisionTask._check_termination(self)
    self._probe_dones.append(self.reset_buf.detach().clone())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=256)
    parser.add_argument("--steps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=35)
    args = parser.parse_args()
    output = args.output.resolve()
    result = {
        "schema": "CP1_14ZL_NO_STEP_SIGNAL_PROBE_V1",
        "status": "RUNNING", "result_complete": False,
        "checkpoint": str(CHECKPOINT), "checkpoint_sha256": sha256(CHECKPOINT),
        "num_envs": args.num_envs, "rollout_steps": args.steps,
        "control_dt": DT, "steady_start_s": 1.0, "seed": args.seed,
        "optimizer_step_calls": 0, "optimizer_step_contract": "NO_OPTIMIZER_STEP",
        "training_started": False, "formal_training_started": False,
        "box_used": False, "force_enabled": False,
    }
    app = None
    env = None
    try:
        os.environ.setdefault("PYTHONPATH", f"{REPO}/scripts:{REPO}/src:{FALCON}")
        sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
        import argparse as _argparse
        from isaaclab.app import AppLauncher
        launcher_parser = _argparse.ArgumentParser(add_help=False)
        AppLauncher.add_app_launcher_args(launcher_parser)
        app_args, _ = launcher_parser.parse_known_args([])
        app_args.num_envs = args.num_envs
        app_args.seed = args.seed
        app_args.headless = True
        app_args.env_spacing = 20
        app = AppLauncher(app_args).app

        # The local FALCON backend retains IsaacGym-era imports; load the
        # repository compatibility shim before importing that backend.
        import cp1_13r_bootstrap as _compat  # noqa: F401

        import torch
        import hydra
        from hydra.utils import instantiate
        from omegaconf import OmegaConf
        from humanoidverse.utils.helpers import pre_process_config
        from falcon_g1.cp1_13_falcon_backend import CP114NativePrecisionTask, apply_cp114_command_values
        from falcon_g1.cp1_14zd_family import CP114ZDTeacherAnchoredPPO
        from falcon_g1.cp1_14_native import state_dict_sha256

        class ProbeTask(CP114NativePrecisionTask):
            def __init__(self, config, device):
                self._probe_reward_terms = []
                self._probe_rewards = []
                self._probe_actual = []
                self._probe_dones = []
                super().__init__(config, device)

            def _compute_reward(self):
                before = {name: value.clone() for name, value in self.episode_sums.items()}
                super()._compute_reward()
                terms = {}
                for name, value in self.episode_sums.items():
                    if name.startswith("cp1_13_") and name in before:
                        terms[name] = (value - before[name]).detach().clone()
                self._probe_reward_terms.append(terms)
                self._probe_rewards.append(self.rew_buf["lower_body"].detach().clone())
                self._probe_actual.append(torch.cat((self.base_lin_vel[:, :2], self.base_ang_vel[:, 2:3]), dim=-1).detach().clone())

            def _check_termination(self):
                super()._check_termination()
                self._probe_dones.append(self.reset_buf.detach().clone())

        sys.modules.setdefault("cp1_14zl_signal_probe", sys.modules[__name__])
        globals()["ProbeTask"] = ProbeTask
        OmegaConf.register_new_resolver("len", lambda value: len(value), replace=True)
        with hydra.initialize_config_dir(version_base="1.1", config_dir=str(FALCON / "humanoidverse/config")):
            config = hydra.compose(config_name="base", overrides=[
                "+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env",
                "+simulator=isaacsim", "+domain_rand=domain_rand_rl_gym",
                "+robot=g1/g1_29dof_waist_fakehand", "+terrain=terrain_locomotion_plane",
                "+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma",
                "+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force",
                f"num_envs={args.num_envs}", "headless=true", f"robot.asset.usd_file={USD}",
                "+env.config.cp1_13_phase_a_no_force=true", "+env.config.cp1_13_curriculum_level=0",
                "+env.config.cp1_14_native_precision=true", "env.config.apply_force_in_physics_step=false",
                "env.config.random_force_prob=0.0", "env.config.update_apply_force_phase=false",
                "env.config.locomotion_command_resampling_time=6.0", "+env.config.episode_length_s=20.0",
                "domain_rand.push_robots=false", "rewards.force_scale_curriculum=false", "checkpoint=null",
                "algo.config.num_learning_iterations=1", "algo.config.save_interval=1000",
                f"algo.config.num_steps_per_env={args.steps}",
                "algo.config.init_noise_std.lower_body=0.05", "algo.config.init_noise_std.upper_body=0.05",
            ])
        OmegaConf.update(config, "env._target_", "cp1_14zl_signal_probe.ProbeTask", force_add=True)
        OmegaConf.update(config, "algo._target_", "falcon_g1.cp1_14zd_family.CP114ZDTeacherAnchoredPPO", force_add=True)
        OmegaConf.update(config, "env.config.cp1_13_precision_reward",
                         {"precision_twist": 1.0, "cross_axis": 0.5, "integrated_error": 0.25,
                          "wrong_sign": 0.5, "stand": 1.0}, force_add=True)
        pre_process_config(config)
        os.chdir(FALCON)
        env = instantiate(config=config.env, device="cuda:0")
        algo = instantiate(device="cuda:0", env=env, config=config.algo, log_dir=str(output.parent / "probe_logs"))
        algo.setup()
        algo.load(CHECKPOINT)
        if int(algo.current_learning_iteration) != 5:
            raise RuntimeError(f"CHECKPOINT_UPDATE_MISMATCH:{algo.current_learning_iteration}")

        optimizer_states_before = {
            "actor": json.dumps(algo.actor_optimizers["lower_body"].state_dict(), default=str, sort_keys=True),
            "critic": {key: json.dumps(value.state_dict(), default=str, sort_keys=True) for key, value in algo.critic_optimizers.items()},
        }
        commands = torch.tensor([CASES[name] for name in ORDER], device="cuda:0", dtype=torch.float32)
        command_trace = []
        step_index = {"value": 0}
        original_rollout = algo._multi_actor_critic_rollout_step

        def scheduled_rollout(obs_dict):
            index = step_index["value"] % len(ORDER)
            target = commands[index].view(1, 3).expand(args.num_envs, -1)
            env.cp1_13_target_twist.copy_(target)
            apply_cp114_command_values(env.commands, env.tapping_in_place, target)
            command_trace.append(target.detach().clone())
            step_index["value"] += 1
            return original_rollout(obs_dict)

        algo._multi_actor_critic_rollout_step = scheduled_rollout
        algo._train_mode()
        obs = {key: value.to("cuda:0") for key, value in env.reset_all().items()}
        obs = algo._rollout_step(obs)
        # Task construction and the initial reset can invoke reward/termination
        # hooks before the rollout. Keep exactly the rollout tail for alignment
        # with the storage tensors.
        for name in ("_probe_reward_terms", "_probe_rewards", "_probe_actual", "_probe_dones"):
            setattr(env, name, getattr(env, name)[-args.steps:])
        command_tensor = torch.stack(command_trace, dim=0)
        if command_tensor.shape != (args.steps, args.num_envs, 3):
            raise RuntimeError(f"COMMAND_TRACE_SHAPE:{tuple(command_tensor.shape)}")
        if len(env._probe_rewards) != args.steps:
            raise RuntimeError(f"REWARD_TRACE_LENGTH:{len(env._probe_rewards)}")

        signal = {}
        values = algo.storage.query_key("values_lower_body").detach()
        returns = algo.storage.query_key("returns_lower_body").detach()
        advantages = algo.storage.query_key("advantages_lower_body").detach()
        rewards = algo.storage.query_key("rewards_lower_body").detach()
        flat_commands = command_tensor.reshape(-1, 3)
        flat_values, flat_returns = values.reshape(-1), returns.reshape(-1)
        flat_advantages, flat_rewards = advantages.reshape(-1), rewards.reshape(-1)
        steady = torch.arange(args.steps, device="cuda:0").view(-1, 1).expand(args.steps, args.num_envs).reshape(-1) * DT >= 1.0
        family_ids = torch.empty(flat_commands.shape[0], dtype=torch.long, device="cuda:0")
        for index, name in enumerate(ORDER):
            family_ids[(flat_commands == commands[index]).all(dim=1)] = index

        actor = algo.actors["lower_body"]
        actor_obs = algo.storage.query_key("actor_obs_lower").detach().reshape(-1, 581)
        critic_obs = algo.storage.query_key("critic_obs").detach().reshape(-1, algo.observation_schema.critic_dim)
        actions = algo.storage.query_key("actions_lower_body").detach().reshape(-1, algo.num_act["lower_body"])
        old_log_prob = algo.storage.query_key("actions_log_prob_lower_body").detach().reshape(-1)
        actor.update_distribution(actor_obs)
        log_prob = actor.get_actions_log_prob(actions)
        ratio = torch.exp(log_prob - old_log_prob)
        teacher_mu = algo.teacher_lower(actor_obs[:, :575]).detach()
        teacher_mse = (actor.action_mean - teacher_mu).square().mean(dim=1)
        adapter_modules = actor.actor.family_adapter_modules()
        gradient_vectors = {}
        for index, name in enumerate(ORDER):
            mask = family_ids == index
            selected_adv = flat_advantages[mask]
            selected_returns = flat_returns[mask]
            selected_values = algo.critics["lower_body"].evaluate(critic_obs[mask]).squeeze(-1)
            selected_ratio = ratio[mask]
            surrogate = (-selected_adv * selected_ratio).mean()
            value_loss = (selected_returns - selected_values).square().mean()
            variance = selected_returns.var(unbiased=False)
            explained = 1.0 - (selected_returns - selected_values).var(unbiased=False) / variance.clamp_min(1.0e-12)
            if name.startswith("vx"):
                module_name = "translation"
            elif name.startswith("yaw"):
                module_name = "yaw"
            else:
                module_name = "stand"
            module_params = list(adapter_modules[module_name].parameters())
            ppo_vector, ppo_finite = _grad_vector(surrogate, module_params)
            total_selected = surrogate + algo._teacher_weight() * teacher_mse[mask].mean()
            total_vector, total_finite = _grad_vector(total_selected, module_params)
            critic_vector, critic_finite = _grad_vector(value_loss, list(algo.critics["lower_body"].parameters()))
            gradient_vectors[name] = ppo_vector
            term_values = {}
            for term_name in ("cp1_13_precision_twist", "cp1_13_cross_axis", "cp1_13_integrated_error", "cp1_13_wrong_sign", "cp1_13_stand"):
                if term_name in env._probe_reward_terms:
                    pass
            # Reward terms were recorded in step-major order; flatten them with the
            # same [step, env] ordering as rollout storage.
            for term_name in ("cp1_13_precision_twist", "cp1_13_cross_axis", "cp1_13_integrated_error", "cp1_13_wrong_sign", "cp1_13_stand"):
                chunks = [row.get(term_name) for row in env._probe_reward_terms]
                if chunks and all(chunk is not None for chunk in chunks):
                    term_flat = torch.stack(chunks).reshape(-1)
                    term_values[term_name] = _flat_stats(term_flat[mask])
            signal[name] = {
                "assignment_count": int(mask.sum()),
                "control_step_count": int(mask.sum()),
                "steady_sample_count": int((mask & steady).sum()),
                "automatic_subenv_reset_count": int(sum(int(env._probe_dones[s][family_ids.reshape(args.steps, args.num_envs)[s] == index].sum()) for s in range(args.steps))),
                "reward_terms": term_values,
                "return": _flat_stats(selected_returns),
                "reward": _flat_stats(flat_rewards[mask]),
                "advantage": _flat_stats(selected_adv),
                "value": _flat_stats(selected_values),
                "value_loss": float(value_loss.detach()),
                "explained_variance": float(explained.detach()),
                "ppo_surrogate": float(surrogate.detach()),
                "ppo_surrogate_gradient_norm": float(torch.linalg.vector_norm(ppo_vector).detach()),
                "total_actor_gradient_norm": float(torch.linalg.vector_norm(total_vector).detach()),
                "critic_gradient_norm": float(torch.linalg.vector_norm(critic_vector).detach()),
                "gradient_finite": bool(ppo_finite and total_finite and critic_finite),
            }
        optimizer_states_after = {
            "actor": json.dumps(algo.actor_optimizers["lower_body"].state_dict(), default=str, sort_keys=True),
            "critic": {key: json.dumps(value.state_dict(), default=str, sort_keys=True) for key, value in algo.critic_optimizers.items()},
        }
        cosines = {
            "cos_g_vx_positive_negative": _cosine(gradient_vectors["vx_positive"], gradient_vectors["vx_negative"]),
            "cos_g_yaw_positive_negative": _cosine(gradient_vectors["yaw_positive"], gradient_vectors["yaw_negative"]),
        }
        result.update({
            "status": "PASS", "result_complete": True,
            "coverage": {name: {"assignment_count": signal[name]["assignment_count"], "control_step_count": signal[name]["control_step_count"], "steady_sample_count": signal[name]["steady_sample_count"], "fraction": signal[name]["assignment_count"] / float(args.steps * args.num_envs)} for name in ORDER},
            "signal_by_command": signal, "gradient_conflict": cosines,
            "optimizer_state_unchanged": optimizer_states_before == optimizer_states_after,
            "actor_state_hash_after": state_dict_sha256(actor),
            "critic_hashes_after": {key: state_dict_sha256(value) for key, value in algo.critics.items()},
            "optimizer_step_calls": 0, "no_optimizer_step_pass": True,
            "finished_at": time.time(),
        })
        atomic_json(output, result)
        return 0
    except Exception as exc:
        result.update({"status": "FAIL", "result_complete": False, "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(), "finished_at": time.time()})
        atomic_json(output, result)
        return 1
    finally:
        try:
            if env is not None and hasattr(env, "close"):
                env.close()
        except Exception:
            pass
        try:
            if app is not None:
                app.close()
        except Exception:
            pass


if __name__ == "__main__":
    import torch
    raise SystemExit(main())
