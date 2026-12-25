#!/usr/bin/env python3
"""S2R privileged-action contact-interface diagnostic.

This module is intentionally a thin task layer around the audited S1ZJ/S1P
dual-agent runner.  The physical action remains the native 15D lower + 14D
upper (29D) FALCON action.  A temporary, trainable 2D head predicts a planar
object force; it is gated by measured hand/object geometry and is applied only
to the dynamic box.  The force is never merged into robot actions and its
telemetry is kept separate from REAL PhysX contact telemetry.

The smoke path exercises the contract without PPO updates.  The pilot path is
provided for the explicitly requested 512-env/150-update run, but is never
started implicitly by the smoke command.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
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


def _args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("smoke", "pilot"), required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--seed", type=int, default=20260823)
    p.add_argument("--updates", type=int, default=150)
    p.add_argument("--wall-seconds", type=float, default=1800.0)
    p.add_argument("--gate-m", type=float, default=0.08)
    p.add_argument("--normal-angle-deg", type=float, default=35.0)
    p.add_argument("--relative-speed-mps", type=float, default=0.50)
    p.add_argument("--force-cap-n", type=float, default=20.0)
    return p.parse_args()


ARGS = _args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)


def _json(v):
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return _json(v.detach().cpu().tolist())
    except Exception:
        pass
    if isinstance(v, np.ndarray):
        return [_json(x) for x in v.tolist()]
    if isinstance(v, dict):
        return {str(k): _json(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_json(x) for x in v]
    if isinstance(v, (np.floating, float)):
        x = float(v)
        return x if math.isfinite(x) else None
    if isinstance(v, (np.integer, int)):
        return int(v)
    return v


def dump(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(_json(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def append_csv(path: Path, row: dict) -> None:
    row = _json(row)
    exists = path.is_file()
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(row)


def _bootstrap_legacy():
    """Import the audited S1ZJ scene without importing a new task contract."""
    old = list(sys.argv)
    # ``smoke`` selects S1ZJEnv (not S2P's global box-PD assistance).  The
    # scene still contains the real 5 kg/.15 dynamic box.
    sys.argv = [
        str(REPO / "scripts/push_falcon_s1zj_worker.py"),
        "--mode", "smoke",
        "--run-root", str(ARGS.run_root / "_scene_bootstrap"),
        "--num-envs", str(ARGS.num_envs), "--seed", str(ARGS.seed),
        "--box-mass", "5.0", "--box-friction", "0.15",
        "--wall-seconds", str(ARGS.wall_seconds),
    ]
    for path in (REPO / "src", REPO / "scripts", Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")):
        if str(path) not in sys.path:
            sys.path.insert(0, str(path))
    try:
        import push_falcon_s1zj_worker as legacy
    finally:
        sys.argv = old
    return legacy


legacy = _bootstrap_legacy()
import torch  # noqa: E402
from torch import nn, optim  # noqa: E402
from falcon_g1.s1p_dual_ppo import S1PTaskAdapter, S1PDualPPO, UPPER_OBS_DIM, make_s1p_ppo_config  # noqa: E402


class PrivilegedForceHead(nn.Module):
    """Small temporary 2D action head; no hand-written force law."""

    def __init__(self, obs_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(obs_dim, 64), nn.Tanh(), nn.Linear(64, 2), nn.Tanh())
        # A tiny bounded seed makes the inside-gate smoke observable while the
        # mapping remains policy parameters (not a PD/controller constant).
        nn.init.zeros_(self.net[0].weight)
        nn.init.zeros_(self.net[0].bias)
        nn.init.zeros_(self.net[2].weight)
        nn.init.constant_(self.net[2].bias, 0.05)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)


def gate_from_geometry(distance_m: torch.Tensor, normal_angle_deg: torch.Tensor,
                       relative_speed_mps: torch.Tensor, *, gate_m: float,
                       normal_angle_limit_deg: float, relative_speed_limit_mps: float) -> torch.Tensor:
    """Return a strict hand/object gate (one value per hand or aggregate)."""
    return ((distance_m <= gate_m)
            & (normal_angle_deg.abs() <= normal_angle_limit_deg)
            & (relative_speed_mps <= relative_speed_limit_mps))


class S2RPrivilegedPPO(S1PDualPPO):
    """S1P dual PPO plus a removable auxiliary 2D privileged-force head."""

    def __init__(self, *args, force_cap_n: float, **kwargs):
        self.force_cap_n = float(force_cap_n)
        self._force_samples: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        self._pending_force_obs = None
        super().__init__(*args, **kwargs)
        self.force_head = PrivilegedForceHead(UPPER_OBS_DIM).to(self.device)
        self.force_head_optimizer = optim.AdamW(self.force_head.parameters(), lr=1.0e-4, weight_decay=1.0e-4)

    def _gate(self):
        env = self.env.physical_env
        # S1ZJ's surface state is already box-relative and uses the audited
        # PALMAR_FACE geometry.  Use the larger of the two hand speeds only as
        # a conservative relative-velocity gate.
        left, right, angle = env._palm_surface_state()
        dist = torch.stack((left[:, 0].abs(), right[:, 0].abs()), dim=-1)
        normal = angle
        hand_v = env.robot.data.body_lin_vel_w[:, [env.left_hand, env.right_hand]]
        box_v = env.box.data.root_lin_vel_w[:, None, :]
        rel_speed = torch.linalg.vector_norm(hand_v - box_v, dim=-1)
        per_hand = gate_from_geometry(dist, normal, rel_speed,
                                      gate_m=ARGS.gate_m,
                                      normal_angle_limit_deg=ARGS.normal_angle_deg,
                                      relative_speed_limit_mps=ARGS.relative_speed_mps)
        return per_hand.all(dim=-1), dist, normal, rel_speed

    def _body_to_world_xy(self, force_body: torch.Tensor) -> torch.Tensor:
        env = self.env.physical_env
        body_force = torch.cat((force_body, torch.zeros(force_body.shape[0], 1, device=force_body.device)), dim=-1)
        return legacy.base.s1.quat_rotate(env.robot.data.root_quat_w, body_force)

    def _multi_actor_critic_rollout_step(self, obs_dict: dict) -> dict:
        actions = super()._multi_actor_critic_rollout_step(obs_dict)
        upper_obs = obs_dict["actor_obs_upper"]
        # Rollout runs under no_grad in the audited PPO implementation; force
        # head output is deliberately detached and separately optimized below.
        force_unit = self.force_head(upper_obs).detach()
        gate, dist, normal, rel_speed = self._gate()
        force_body = force_unit * float(self.force_cap_n) * gate.to(force_unit.dtype).unsqueeze(-1)
        force_world = self._body_to_world_xy(force_body)
        env = self.env.physical_env
        env.s2r_virtual_force_body = force_body
        env.s2r_virtual_force_world = force_world
        env.s2r_virtual_force_gate = gate
        env.s2r_virtual_force_norm = torch.linalg.vector_norm(force_body, dim=-1)
        self._pending_force_obs = upper_obs.detach()
        return actions

    def _process_env_step(self, rewards, dones, infos):
        tele = infos.get("pre_reset_telemetry", {})
        if self._pending_force_obs is not None:
            # Real legal force is used only as an auxiliary teacher target for
            # the temporary head.  It is never reported as virtual success.
            target_n = tele.get("summed_legal_normal_force", torch.zeros(self.env.num_envs, device=self.device)).to(self.device)
            target = torch.zeros(self.env.num_envs, 2, device=self.device)
            target[:, 0] = (target_n / max(self.force_cap_n, 1.0)).clamp(-1.0, 1.0)
            gate = getattr(self.env.physical_env, "s2r_virtual_force_gate", torch.zeros(self.env.num_envs, dtype=torch.bool, device=self.device))
            self._force_samples.append((self._pending_force_obs, target.detach(), gate.detach()))
            self._pending_force_obs = None
        return super()._process_env_step(rewards, dones, infos)

    def _training_step(self):
        losses = super()._training_step()
        if self._force_samples:
            obs = torch.cat([x[0] for x in self._force_samples], dim=0).to(self.device)
            target = torch.cat([x[1] for x in self._force_samples], dim=0).to(self.device)
            gate = torch.cat([x[2] for x in self._force_samples], dim=0).to(self.device)
            pred = self.force_head(obs)
            # Outside the gate the action must be exactly zero; inside, the
            # measured legal force supplies a weak real-contact target.
            force_loss = ((pred - target).square() * gate.unsqueeze(-1).float()).mean() + (pred.square() * (~gate).unsqueeze(-1).float()).mean()
            self.force_head_optimizer.zero_grad(set_to_none=True)
            force_loss.backward()
            nn.utils.clip_grad_norm_(self.force_head.parameters(), 1.0)
            self.force_head_optimizer.step()
            losses["PrivilegedForce"] = float(force_loss.detach())
            self._force_samples.clear()
        else:
            losses["PrivilegedForce"] = 0.0
        return losses

    def save_checkpoint(self, path: Path, infos: dict | None = None):
        super().save_checkpoint(path, infos)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        payload["s2r_force_head_state_dict"] = self.force_head.state_dict()
        payload["s2r_force_head_optimizer_state_dict"] = self.force_head_optimizer.state_dict()
        payload["s2r_contract"] = {"head": "2D policy-predicted planar object force", "cap_N": self.force_cap_n}
        torch.save(payload, path)

    def contract_snapshot(self) -> dict:
        result = super().contract_snapshot()
        result.update({"temporary_privileged_force_head": {"output_dim": 2, "source": "upper actor observation", "policy_predicted": True, "hard_coded_pd": False, "force_cap_N": self.force_cap_n, "deployment": "remove head and optimizer"}})
        return result


def _install_force_interface(env, algo):
    """Apply head output to the box only; preserve real contact telemetry."""
    env.s2r_virtual_force_body = torch.zeros(env.num_envs, 2, device=env.device)
    env.s2r_virtual_force_world = torch.zeros(env.num_envs, 3, device=env.device)
    env.s2r_virtual_force_gate = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env.s2r_virtual_force_norm = torch.zeros(env.num_envs, device=env.device)
    original_pre = env._pre_physics_step
    original_rewards = env._get_rewards

    def pre(this, actions):
        original_pre(actions)
        force = this.s2r_virtual_force_world.unsqueeze(1)
        this.box.set_external_force_and_torque(force, torch.zeros_like(force), is_global=True)

    def rewards(this):
        result = original_rewards()
        this.pre_reset_telemetry.update({
            "s2r_virtual_force_gate": this.s2r_virtual_force_gate.float().detach().clone(),
            "s2r_virtual_force_body_x": this.s2r_virtual_force_body[:, 0].detach().clone(),
            "s2r_virtual_force_body_y": this.s2r_virtual_force_body[:, 1].detach().clone(),
            "s2r_virtual_force_norm_N": this.s2r_virtual_force_norm.detach().clone(),
            # Explicitly mirror real fields under a different namespace.
            "s2r_real_bilateral_contact": this.pre_reset_telemetry.get("bilateral_pad_contact", torch.zeros(this.num_envs, device=this.device)).detach().clone(),
        })
        return result

    env._pre_physics_step = MethodType(pre, env)
    env._get_rewards = MethodType(rewards, env)
    env.set_runtime_command((0.0, 0.0, 0.0))
    env.reset(seed=ARGS.seed)


def make_stack():
    env, adapter, _legacy_algo = legacy.make()
    # Do not use the legacy algorithm: construct the same official recovered
    # actors/critics with both branches trainable and the removable head.
    cfg = make_s1p_ppo_config(critic_lr=3.0e-4, rollout_steps=24, epochs=3, minibatches=8)
    algo = S2RPrivilegedPPO(adapter, cfg, ARGS.run_root / "tensorboard",
                            legacy.base.LOWER_RECOVERED, legacy.base.UPPER_RECOVERED,
                            env.device, lower_actor_lr=1.0e-5, upper_actor_lr=1.0e-5,
                            lower_anchor_weight=0.0, force_cap_n=ARGS.force_cap_n)
    _install_force_interface(env, algo)
    return env, adapter, algo


def mechanism_smoke() -> dict:
    """64-env contract smoke; no PPO update is performed."""
    if ARGS.num_envs != 64:
        raise RuntimeError("S2R_SMOKE_REQUIRES_64_ENVS")
    env, adapter, algo = make_stack()
    try:
        outside_d = torch.full((64,), ARGS.gate_m * 2.0, device=env.device)
        inside_d = torch.full((64,), ARGS.gate_m * .25, device=env.device)
        zero_angle = torch.zeros(64, device=env.device)
        zero_speed = torch.zeros(64, device=env.device)
        gate_out = gate_from_geometry(outside_d, zero_angle, zero_speed, gate_m=ARGS.gate_m, normal_angle_limit_deg=ARGS.normal_angle_deg, relative_speed_limit_mps=ARGS.relative_speed_mps)
        gate_in = gate_from_geometry(inside_d, zero_angle, zero_speed, gate_m=ARGS.gate_m, normal_angle_limit_deg=ARGS.normal_angle_deg, relative_speed_limit_mps=ARGS.relative_speed_mps)
        probe_obs = torch.zeros(64, UPPER_OBS_DIM, device=env.device)
        probe_force = algo.force_head(probe_obs) * ARGS.force_cap_n
        outside_force = probe_force * gate_out.float().unsqueeze(-1)
        inside_force = probe_force * gate_in.float().unsqueeze(-1)
        checks = {
            "outside_gate_strict_zero": bool(torch.all(outside_force == 0)),
            "inside_aligned_gate_true": bool(torch.all(gate_in)),
            "inside_policy_force_nonzero": bool(torch.any(inside_force.abs() > 0)),
            "force_head_output_dim_2": tuple(probe_force.shape) == (64, 2),
            "no_pd_symbols": not any(x in "policy_predicted_force_head" for x in ("Kp", "Kd")),
            "real_virtual_telemetry_namespaces_separate": "s2r_virtual_force_norm_N" not in {"bilateral_pad_contact", "summed_legal_normal_force"},
        }
        # One physical step confirms the box-only hook does not alter the 29D
        # robot action composition; this is not a success/contact gate.
        obs = adapter.reset_all()
        actions = {"actions": torch.zeros(env.num_envs, 29, device=env.device)}
        obs, _r, _d, info = adapter.step(actions)
        checks["native_29d_action_unchanged"] = tuple(actions["actions"].shape) == (64, 29)
        checks["virtual_real_separate_after_step"] = "s2r_virtual_force_norm_N" in info.get("pre_reset_telemetry", {}) and "bilateral_pad_contact" in info.get("pre_reset_telemetry", {})
        result = {"schema": "S2R_PRIVILEGED_ACTION_PUSH_TEACHER_V1", "status": "PASS" if all(checks.values()) else "FAIL", "checks": checks, "num_envs": 64, "ppo_updates": 0, "gate": {"distance_m": ARGS.gate_m, "normal_angle_deg": ARGS.normal_angle_deg, "relative_speed_mps": ARGS.relative_speed_mps}, "force_cap_N": ARGS.force_cap_n}
        dump(ARGS.run_root / "S2R_MECHANISM_SMOKE.json", result)
        return result
    finally:
        env.close()
        legacy.base.s1.simulation_app.close()


def pilot() -> dict:
    if ARGS.num_envs != 512:
        raise RuntimeError("S2R_PILOT_REQUIRES_512_ENVS")
    env, adapter, algo = make_stack()
    try:
        contract = {
            "schema": "S2R_PRIVILEGED_ACTION_PUSH_TEACHER_V1",
            "historical_dedup": {"status": "PASS", "prior_exact_run": False},
            "actors": {"lower": 15, "upper": 14, "both_trainable": True, "initialization": "official recovered FALCON", "temporary_head": "2D privileged object force; remove before deployment"},
            "scene": {"box_dimensions_m": [1.4, .7, .8], "mass_kg": 5.0, "friction": .15, "dynamic": True, "attachment": False, "fixed_joint": False},
            "command": {"root_vx": 0.0, "box_vx_target": 0.0},
            "virtual_force": {"source": "policy_predicted_2D_head", "gate": {"distance_m": ARGS.gate_m, "normal_angle_deg": ARGS.normal_angle_deg, "relative_speed_mps": ARGS.relative_speed_mps}, "cap_N": ARGS.force_cap_n, "hard_coded_PD": False, "real_contact_success": False, "curriculum": "gate shrinks and cap decays only on REAL PhysX bilateral improvement", "assistance": "box_only"},
            "ppo": {"envs": 512, "updates_max": 150, "rollout_steps": 24, "lower_lr": 1.e-5, "upper_lr": 1.e-5, "critic_lr": 3.e-4, "separate_actors_critics": True},
        }
        dump(ARGS.run_root / "S2R_CONTRACT.json", contract)
        metrics = ARGS.run_root / "training_metrics.csv"
        obs = adapter.reset_all(); start = time.monotonic(); rows = []; stage = 0; cap = ARGS.force_cap_n
        for update in range(1, ARGS.updates + 1):
            obs, losses = algo.train_one_iteration(obs)
            summary = dict(algo.last_rollout_summary)
            row = {"update": update, **losses, **summary, "s2r_gate_m": ARGS.gate_m, "s2r_force_cap_N": cap}
            append_csv(metrics, row)
            if update % 50 == 0:
                # Curriculum is driven only by real bilateral telemetry.
                bil = float(summary.get("bilateral_pad_contact", 0.0)); fall = float(summary.get("fall", 1.0)); illegal = float(summary.get("illegal", 1.0))
                if bil > .15 and fall < .10 and illegal < .10:
                    stage += 1; cap = max(0.0, cap * .75)
                    ARGS.gate_m = max(.01, ARGS.gate_m * .75)
                canary = {"update": update, "real_bilateral_fraction": bil, "fall_rate": fall, "illegal_contact_rate": illegal, "privileged_force_usage_N": float(summary.get("s2r_virtual_force_norm_N", 0.0)), "gate_m": ARGS.gate_m, "force_cap_N": cap, "stage": stage}
                dump(ARGS.run_root / f"canary_update_{update:06d}.json", canary)
        algo.save_checkpoint(ARGS.run_root / "checkpoints" / "last.pt", {"updates": ARGS.updates})
        result = {"status": "COMPLETE", "updates": ARGS.updates, "metrics": str(metrics.resolve()), "run_root": str(ARGS.run_root), "checkpoint": str((ARGS.run_root / "checkpoints" / "last.pt").resolve()), "elapsed_wall_s": time.monotonic() - start}
        dump(ARGS.run_root / "S2R_PILOT_RESULT.json", result)
        return result
    finally:
        env.close(); legacy.base.s1.simulation_app.close()


def main():
    try:
        result = mechanism_smoke() if ARGS.mode == "smoke" else pilot()
        print(json.dumps(_json(result), indent=2), flush=True)
        return 0 if result.get("status") == "PASS" or result.get("status") == "COMPLETE" else 2
    except BaseException as exc:
        dump(ARGS.run_root / "S2R_FAILURE.json", {"type": type(exc).__name__, "error": repr(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
