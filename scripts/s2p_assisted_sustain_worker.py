#!/usr/bin/env python3
"""S2P assisted sustain Push-FALCON pilot.

This worker deliberately reuses the audited S1ZO Isaac scene and S1W dual
agent PPO implementation, but replaces S1ZO's constant world force with a
box-only, position/velocity feedback assistance controller.  It is kept in a
separate entry point so historical S1ZO runs and their semantics remain
reproducible.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from pathlib import Path
from types import MethodType

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("smoke", "pilot"), required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--seed", type=int, default=20260822)
    p.add_argument("--updates", type=int, default=300)
    p.add_argument("--wall-seconds", type=float, default=2400.0)
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)
for path in (REPO / "src", REPO / "scripts", FALCON):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, default=_json_default) + "\n")
    tmp.replace(path)


def _json_default(value):
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
    except Exception:
        pass
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    return str(value)


def _append_csv(path: Path, row: dict) -> None:
    clean = {key: _json_default(value) if not isinstance(value, (str, bool, int, float)) else value for key, value in row.items()}
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(clean))
        if not exists:
            writer.writeheader()
        writer.writerow(clean)


def _import_legacy():
    # The legacy worker parses its command line at import time.  Supplying its
    # existing S1ZO mode gives us the audited scene/model bootstrap; no S1ZO
    # training function is called.
    old_argv = list(sys.argv)
    sys.argv = [
        str(REPO / "scripts/push_falcon_s1zj_worker.py"),
        "--mode", "s1zo_smoke",
        "--run-root", str(ARGS.run_root),
        "--num-envs", str(ARGS.num_envs),
        "--seed", str(ARGS.seed),
        "--box-mass", "5.0",
        "--box-friction", "0.15",
        "--wall-seconds", str(ARGS.wall_seconds),
    ]
    try:
        import push_falcon_s1zj_worker as legacy
    finally:
        sys.argv = old_argv
    return legacy


legacy = _import_legacy()
import torch  # noqa: E402


class S2PInterface:
    """Installs the S2P interface on an already-created S1ZO environment."""

    DT = float(legacy.base.CONTROL_DT)
    MAX_FORCE_N = 24.0
    KP_N_PER_M = 120.0
    KD_NS_PER_M = 20.0
    PRELOAD_S = 0.5
    RAMP_S = 1.5

    def __init__(self, env):
        self.env = env
        n = int(env.num_envs)
        device = env.device
        self.reset_box_pos = torch.zeros(n, 3, device=device)
        self.force_world = torch.zeros(n, 1, 3, device=device)
        self.force_norm = torch.zeros(n, device=device)
        self.lambda_value = 1.0
        self.velocity_weight = 0.0
        self.install()

    def install(self):
        env = self.env
        env.s2p_assistance_lambda = 1.0
        env.s2p_assistance_force_norm = self.force_norm
        env.s2p_assistance_force_world = self.force_world
        env.s2p_reset_box_pos = self.reset_box_pos
        env.s2p_kp = self.KP_N_PER_M
        env.s2p_kd = self.KD_NS_PER_M
        env.s2p_max_force = self.MAX_FORCE_N
        env.s2p_preload_s = self.PRELOAD_S
        env.s2p_ramp_s = self.RAMP_S
        env.assistance_velocity_reward_weight = 0.0
        env.assistance_force_N = 0.0
        env.assistance_scale = 1.0

        # Keep the original bound method for the reward/telemetry chain.
        env._s2p_original_upper_reward_terms = env._upper_reward_terms
        env._s2p_original_get_rewards = env._get_rewards

        def set_lambda(this, value: float):
            this.s2p_assistance_lambda = float(np.clip(value, 0.0, 1.0))
            this.assistance_velocity_reward_weight = 1.0 - this.s2p_assistance_lambda
            this.assistance_scale = this.s2p_assistance_lambda

        def reset_idx(this, env_ids=None):
            # S1ZO already performs the audited subset reset.  Initialize only
            # S2P's own per-env state using the same subset.
            this._s2p_original_reset_idx(env_ids)
            ids = this.robot._ALL_INDICES if env_ids is None else env_ids
            this.s2p_reset_box_pos[ids] = this.box.data.root_pos_w[ids].detach()
            this.s2p_assistance_force_world[ids] = 0.0
            this.s2p_assistance_force_norm[ids] = 0.0

        def set_box_assistance(this, env_ids=None, force_N=None):
            # Reset calls pass force_N=0.0.  The normal pre-physics path uses
            # the closed-loop error controller below.
            if env_ids is None:
                ids = this.robot._ALL_INDICES
            else:
                ids = env_ids
            count = int(ids.numel())
            if force_N is not None:
                force = torch.zeros(count, 1, 3, device=this.device)
                force[:, 0, 0] = float(force_N)
            else:
                step = this.episode_step[ids].to(dtype=this.box.data.root_pos_w.dtype)
                t = step * self.DT
                u = ((t - self.PRELOAD_S) / self.RAMP_S).clamp(0.0, 1.0)
                smooth = u * u * u * (10.0 - 15.0 * u + 6.0 * u * u)
                # Integral of smoothstep, used for the moving position target.
                distance = torch.where(
                    t <= self.PRELOAD_S,
                    torch.zeros_like(t),
                    torch.where(
                        t < self.PRELOAD_S + self.RAMP_S,
                        0.30 * self.RAMP_S * (2.5 * u**4 - 3.0 * u**5 + u**6),
                        0.30 * self.RAMP_S + 0.30 * (t - self.PRELOAD_S - self.RAMP_S),
                    ),
                )
                vref = torch.where(t < self.PRELOAD_S, torch.zeros_like(t), 0.30 * smooth)
                pref = this.s2p_reset_box_pos[ids].clone()
                pref[:, 0] += distance
                pbox = this.box.data.root_pos_w[ids]
                vbox = this.box.data.root_lin_vel_w[ids]
                raw = this.s2p_kp * (pref - pbox) + this.s2p_kd * (vref[:, None] * torch.tensor((1.0, 0.0, 0.0), device=this.device) - vbox)
                norm = torch.linalg.vector_norm(raw, dim=-1).clamp_min(1.0e-6)
                scale = torch.minimum(torch.ones_like(norm), torch.full_like(norm, this.s2p_max_force) / norm)
                force = (raw * scale[:, None] * float(this.s2p_assistance_lambda)).view(count, 1, 3)
                this.s2p_assistance_force_world[ids] = force
                this.s2p_assistance_force_norm[ids] = torch.linalg.vector_norm(force[:, 0], dim=-1)
                this.assistance_force_N = float(this.s2p_assistance_force_norm.mean().detach())
                this.assistance_scale = float(this.s2p_assistance_lambda)
            this.box.set_external_force_and_torque(force, torch.zeros_like(force), env_ids=env_ids, is_global=True)

        def pre_physics(this, actions):
            this._s2p_original_pre_physics_step(actions)
            this._set_box_assistance()

        def upper_reward_terms(this, q, torque, force_norm, terminated):
            terms, aux = this._s2p_original_upper_reward_terms(q, torque, force_norm, terminated)
            # Weak normalized cost; it cannot dominate contact or locomotion
            # terms, but makes the assistance magnitude visible to PPO.
            penalty = (this.s2p_assistance_force_norm / this.s2p_max_force).clamp(0.0, 1.0)
            terms["s2p_assistance_force_penalty"] = penalty
            aux["s2p_assistance_force_penalty"] = penalty
            return terms, aux

        def get_rewards(this):
            result = this._s2p_original_get_rewards()
            tele = this.pre_reset_telemetry
            step = this.episode_step.to(dtype=this.box.data.root_pos_w.dtype)
            t = step * self.DT
            stage = torch.where(t < self.PRELOAD_S, torch.zeros_like(t), torch.where(t < self.PRELOAD_S + self.RAMP_S, torch.ones_like(t), torch.full_like(t, 2.0)))
            tele.update({
                "s2p_lambda": torch.full((this.num_envs,), float(this.s2p_assistance_lambda), device=this.device),
                "s2p_assistance_force_mean_N": this.s2p_assistance_force_norm.detach().clone(),
                "s2p_assistance_force_peak_N": this.s2p_assistance_force_norm.detach().clone(),
                "s2p_assistance_force_penalty": (this.s2p_assistance_force_norm / this.s2p_max_force).clamp(0.0, 1.0).detach().clone(),
                "s2p_stage": stage.detach().clone(),
                "s2p_preload_ref_vx": (stage == 0).to(dtype=this.box.data.root_pos_w.dtype),
                "s2p_ramp_ref_vx": (stage == 1).to(dtype=this.box.data.root_pos_w.dtype),
            })
            return result

        env._s2p_original_reset_idx = env._reset_idx
        env._s2p_original_pre_physics_step = env._pre_physics_step
        env._set_lambda = MethodType(set_lambda, env)
        env._reset_idx = MethodType(reset_idx, env)
        env._set_box_assistance = MethodType(set_box_assistance, env)
        env._pre_physics_step = MethodType(pre_physics, env)
        env._upper_reward_terms = MethodType(upper_reward_terms, env)
        env._get_rewards = MethodType(get_rewards, env)
        # The original S1ZO reward has no assistance penalty key.  Add it to
        # the live environment scale dictionary after construction.
        env.UPPER_SCALES = dict(env.UPPER_SCALES)
        env.UPPER_SCALES["s2p_assistance_force_penalty"] = -0.05

    def set_lambda(self, value: float):
        self.lambda_value = float(np.clip(value, 0.0, 1.0))
        self.velocity_weight = 1.0 - self.lambda_value
        self.env._set_lambda(self.lambda_value)


def _make_env():
    # Generate the weak reference file expected by the reused S1ZO scene.
    legacy.build_s1zo_reference(ARGS.run_root)
    env, adapter, algo = legacy.make()
    interface = S2PInterface(env)
    # The first reset performed by legacy.make predates the interface hook;
    # reset once more so all S2P per-env state and near-contact preload are
    # initialized through the new subset-safe reset path.
    adapter.reset_all()
    return env, adapter, algo, interface


def _finite_algo(algo, losses):
    finite_loss = all(math.isfinite(float(value)) for value in losses.values())
    finite_params = all(bool(torch.isfinite(param).all()) for module in list(algo.actors.values()) + list(algo.critics.values()) for param in module.parameters())
    grads = [param.grad for module in list(algo.actors.values()) + list(algo.critics.values()) for param in module.parameters() if param.grad is not None]
    finite_grads = bool(grads) and all(bool(torch.isfinite(grad).all()) for grad in grads)
    return finite_loss and finite_params and finite_grads, finite_loss, finite_grads


def _summary(algo, interface):
    s = dict(algo.last_rollout_summary)
    def get(name, default=0.0):
        value = s.get(name, default)
        try:
            return float(value)
        except Exception:
            return float(default)
    return {
        "fall_rate": get("fall"),
        "survival_fraction": 1.0 - get("fall"),
        "bilateral_fraction": get("bilateral_pad_contact"),
        "longest_bilateral_s": get("bilateral_contact_duration_s"),
        "legal_normal_force_N": get("summed_legal_normal_force"),
        "illegal_contact_rate": get("illegal"),
        "box_vx_mps": get("box_vx"),
        "root_vx_mps": get("base_vx"),
        "assist_force_mean_N": get("s2p_assistance_force_mean_N", float(interface.env.assistance_force_N)),
        "assist_force_peak_N": get("s2p_assistance_force_peak_N", float(interface.env.assistance_force_N)),
        "lambda": float(interface.lambda_value),
        "stage_mean": get("s2p_stage"),
    }


def _write_contract(env, algo, interface):
    contract = {
        "schema": "S2P_ASSISTED_SUSTAIN_DUAL_AGENT_V1",
        "historical_dedup": {"exact_pd_run_found": False, "closest_run": str(RUNS / "s1zo_object_loop_20260818_001")},
        "initialization": "official recovered FALCON lower15+upper14; all trainable; no S2J/S2K/S2L/S2M checkpoint",
        "actors_critics": algo.contract_snapshot(),
        "physical_scene": {"box_dimensions_m": [1.4, 0.7, 0.8], "mass_kg": 5.0, "friction": 0.15, "dynamic": True, "collision": True, "attachment": False, "fixed_joint": False},
        "reset": {"mode": "SUSTAIN_ONLY", "pad_gap_m": [0.0, 0.002], "preload_s": 0.5, "ramp_s": 1.5, "ramp": "minimum_jerk 0->0.3", "approach_training": False, "acquire_training": False},
        "assistance": {"formula": "lambda*clip(Kp*(pref-pbox)+Kd*(vref-vbox))", "applies_to": "box_only", "Kp_N_per_m": interface.KP_N_PER_M, "Kd_Ns_per_m": interface.KD_NS_PER_M, "max_force_N": interface.MAX_FORCE_N, "lambda_schedule": [1.0, 0.75, 0.5, 0.25, 0.0], "velocity_reward_weight": "1-lambda", "force_penalty_weight": -0.05},
        "command": {"desired_root_vx": 0.3, "desired_box_twist": [0.3, 0.0, 0.0], "walking": True},
        "ppo": {"num_envs": ARGS.num_envs, "rollout_steps": 24, "epochs": 3, "minibatches": 8, "critic_lr": 3e-4, "lower_actor_lr": 2e-7, "upper_actor_lr": 1e-5, "separate_actors": True, "separate_critics": True},
        "reward": {"contact_persistence_force_balance_illegal": "inherited S1ZO/S1ZJ terms", "velocity_gate": "inherited legal bilateral contact; additionally weighted by 1-lambda", "assistance_penalty": "-0.05*clip(||Fassist||/24,0,1)"},
        "official_sources": {"lower": str(algo.provenance.get("lower_source")), "upper": str(algo.provenance.get("upper_source")), "official_onnx_sha256": algo.provenance.get("official_onnx_sha256")},
    }
    _dump(ARGS.run_root / "s2p_resolved_contract.json", contract)


def run_smoke():
    if ARGS.num_envs != 64:
        raise RuntimeError("S2P_SMOKE_REQUIRES_64_ENVS")
    env, adapter, algo, interface = _make_env()
    try:
        _write_contract(env, algo, interface)
        interface.set_lambda(1.0)
        metrics = ARGS.run_root / "training_metrics.csv"
        checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True)
        obs = adapter.reset_all()
        rows = []
        finite = True; grads = True
        for update in range(1, 3):
            obs, losses = algo.train_one_iteration(obs)
            ok, loss_ok, grad_ok = _finite_algo(algo, losses)
            finite &= ok; grads &= grad_ok
            row = {"update": update, **losses, **algo.last_rollout_summary, "s2p_lambda": interface.lambda_value, "s2p_assistance_force_mean_N": interface.env.assistance_force_N}
            _append_csv(metrics, row); rows.append(row)
            algo.save_checkpoint(checkpoints / f"iteration_{update:06d}.pt", {"kind": "s2p_smoke", "update": update, "finite": ok})
        algo.save_checkpoint(checkpoints / "s2p_smoke.pt", {"kind": "s2p_smoke", "updates": 2})
        telemetry_keys = sorted(algo.last_rollout_summary)
        result = {"status": "PASS" if finite and grads and "s2p_assistance_force_mean_N" in telemetry_keys else "FAIL", "real_ppo_updates": 2, "losses_finite": finite, "gradients_finite": grads, "num_envs": 64, "metrics": str(metrics.resolve()), "checkpoint": str((checkpoints / "s2p_smoke.pt").resolve()), "telemetry_keys": telemetry_keys, "lower_actor_lr": 2e-7, "upper_actor_lr": 1e-5, "critic_lr": 3e-4}
        _dump(ARGS.run_root / "s2p_smoke.json", result)
        print(json.dumps(result, indent=2), flush=True)
        return 0 if result["status"] == "PASS" else 2
    finally:
        env.close(); legacy.base.s1.simulation_app.close()


def _should_reduce_lambda(previous, current):
    # A checkpoint is eligible when the sustain indicators are present and no
    # safety signal is elevated.  Early zero-assistance failures do not stop
    # the pilot; they simply keep lambda at its current stage.
    return current["bilateral_fraction"] >= 0.50 and current["fall_rate"] <= 0.10 and current["illegal_contact_rate"] <= 0.05


def run_pilot():
    if ARGS.num_envs != 512:
        raise RuntimeError("S2P_PILOT_REQUIRES_512_ENVS")
    env, adapter, algo, interface = _make_env()
    try:
        _write_contract(env, algo, interface)
        checkpoints = ARGS.run_root / "checkpoints"; checkpoints.mkdir(parents=True, exist_ok=True)
        metrics = ARGS.run_root / "training_metrics.csv"; metrics.unlink(missing_ok=True)
        status = ARGS.run_root / "pilot_status.json"
        dump = {"status": "RUNNING", "task": "S2P_ASSISTED_SUSTAIN_DUAL_AGENT_V1", "updates_target": ARGS.updates, "num_envs": ARGS.num_envs, "wall_seconds": ARGS.wall_seconds, "lambda_schedule": [1.0, .75, .5, .25, 0.0]}
        _dump(status, dump)
        interface.set_lambda(1.0)
        obs = adapter.reset_all(); start = time.monotonic(); updates = 0; stage_index = 0; previous = None; worsening = 0; checkpoint_canaries = []
        while updates < ARGS.updates and time.monotonic() - start < ARGS.wall_seconds:
            updates += 1
            obs, losses = algo.train_one_iteration(obs)
            ok, loss_ok, grad_ok = _finite_algo(algo, losses)
            if not ok:
                raise RuntimeError("S2P_NONFINITE_UPDATE")
            summary = _summary(algo, interface)
            row = {"update": updates, "elapsed_wall_s": time.monotonic() - start, **losses, **algo.last_rollout_summary, **{f"s2p_{k}": v for k, v in summary.items()}}
            _append_csv(metrics, row)
            if updates % 50 == 0:
                checkpoint = checkpoints / f"iteration_{updates:06d}.pt"
                algo.save_checkpoint(checkpoint, {"kind": "s2p_assisted_sustain", "update": updates, "canary": summary, "gradient_finite": grad_ok})
                if previous is not None and summary["bilateral_fraction"] < previous["bilateral_fraction"] and summary["legal_normal_force_N"] < previous["legal_normal_force_N"] and summary["box_vx_mps"] < previous["box_vx_mps"] and summary["fall_rate"] >= previous["fall_rate"] and summary["illegal_contact_rate"] >= previous["illegal_contact_rate"]:
                    worsening += 1
                else:
                    worsening = 0
                eligible = _should_reduce_lambda(previous, summary)
                if eligible and stage_index < 4:
                    stage_index += 1
                    interface.set_lambda([1.0, .75, .5, .25, 0.0][stage_index])
                previous = summary
                canary = {"update": updates, "checkpoint": str(checkpoint.resolve()), "eligible_for_lambda_decay": eligible, "stage_index": stage_index, **summary}
                checkpoint_canaries.append(canary); _dump(ARGS.run_root / f"canary_update_{updates:06d}.json", canary)
                _dump(status, {**dump, "status": "RUNNING", "update": updates, "lambda": interface.lambda_value, "canaries": checkpoint_canaries, "last_checkpoint": str(checkpoint.resolve())})
                if worsening >= 3:
                    _dump(status, {**dump, "status": "STOPPED_CORE_METRICS_WORSENED", "update": updates, "canaries": checkpoint_canaries})
                    break
        interface.set_lambda(0.0)
        last = checkpoints / "last.pt"; algo.save_checkpoint(last, {"kind": "s2p_assisted_sustain_last", "updates": updates, "canaries": checkpoint_canaries})
        result = {"status": "COMPLETE" if updates >= ARGS.updates else "TIME_LIMIT_OR_STOPPED", "updates": updates, "elapsed_wall_s": time.monotonic() - start, "last_checkpoint": str(last.resolve()), "metrics": str(metrics.resolve()), "canaries": checkpoint_canaries, "final_lambda": interface.lambda_value}
        _dump(status, result); print(json.dumps(result, indent=2), flush=True); return 0 if result["status"] == "COMPLETE" else 3
    finally:
        env.close(); legacy.base.s1.simulation_app.close()


def main():
    try:
        return run_smoke() if ARGS.mode == "smoke" else run_pilot()
    except BaseException as error:
        _dump(ARGS.run_root / "s2p_worker_failure.json", {"mode": ARGS.mode, "exception_type": type(error).__name__, "exception": repr(error), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
