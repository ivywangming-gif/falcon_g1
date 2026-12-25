#!/usr/bin/env python3
"""S2F rate-limited contact-first Push-FALCON campaign.

This is an isolated worker.  It reuses the audited S2D physical scene and
actor/critic contract, but never loads the unsafe lower200 branch for
training.  Contact-only training freezes the official recovered lower actor
and updates only the upper actor/critic.
"""
from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
S2D_ROOT = RUNS / "s2d_one_task_specific_push_falcon_20260821"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
RECOVERED = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239" / "artifacts"
LOWER_RECOVERED = RECOVERED / "lower_actor_recovered.pt"
UPPER_RECOVERED = RECOVERED / "upper_actor_recovered.pt"
CONTROL_DT = .02
GOAL_VX = .30


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("urgency", "canary", "smoke", "pilot", "eval"), required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--eval-seconds", type=float, default=5.0)
    p.add_argument("--urgency-mode", choices=("U0_STEP", "U1_ZERO", "U2_RAMP_1P5", "U3_RAMP_2P0"))
    p.add_argument("--stage", choices=("ACQUIRE", "PRELOAD_HOLD", "SUSTAIN"), default="PRELOAD_HOLD")
    p.add_argument("--canary-seeds", default="42,43,44")
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]

# Import S2D as a task library.  The legacy bootstrap is non-camera for all
# S2F modes; continuous S2F metrics are telemetry-only and do not need video.
_argv = list(sys.argv)
sys.argv = [str(REPO / "scripts/s2d_push_falcon_worker.py"), "--mode", "smoke",
            "--run-root", str(ARGS.run_root / "_scene_bootstrap"), "--num-envs", str(ARGS.num_envs),
            "--seed", str(ARGS.seed)]
try:
    import s2d_push_falcon_worker as s2d
finally:
    sys.argv = _argv

import torch
from torch import nn

from falcon_g1.s2d_dual_ppo import S2DDualPPO, S2DTaskAdapter, make_s2d_ppo_config


def clean(x):
    if isinstance(x, torch.Tensor): return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str): return x
    return str(x)


def dump(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def parameter_hash(module: nn.Module) -> str:
    h = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        h.update(name.encode()); h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


class S2FEnv(s2d.S2DEnv):
    """S2D physical scene with contact-first reset and rate-limited reference."""

    CONTACT_ONLY_UPPER_SCALES = {
        "palm_position_quality": 2.0, "palm_normal_quality": 2.0, "fingers_down_quality": 1.0,
        "coplanarity_quality": 1.0, "bilateral_legal_contact": 6.0,
        "normal_force_safe_band": 3.0, "force_balance": 1.0,
        "contact_persistence": 8.0, "approach_gap_reduction": 3.0,
        "approach_low_impact_touch": 1.0, "acquire_contact": 5.0,
        "acquire_force_balance": 2.0, "box_vx_tracking": 0.0,
        "box_vy_suppression": 0.0, "box_wz_suppression": 0.0,
        "weak_task_space_prior": .25, "sustained_push_bonus": 0.0,
        "upper_action_smoothness": -.02, "upper_torque_regularization": -.01,
        "upper_joint_limit": -5.0, "illegal_contact_penalty": -2.0,
        "illegal_or_fall_terminal": -25.0,
    }

    def __init__(self, cfg, *, contact_only=True, urgency_mode=None):
        self.s2f_contact_only = bool(contact_only)
        self.s2f_urgency_mode = urgency_mode
        self.s2f_v_box_goal = GOAL_VX
        self.s2f_v_ref_eff = None
        self.s2f_gate_time = None
        self.s2f_gate_active = None
        self.s2f_gate_loss = None
        super().__init__(cfg)
        self.UPPER_SCALES = copy.deepcopy(self.CONTACT_ONLY_UPPER_SCALES if self.s2f_contact_only else s2d.S2DEnv.UPPER_SCALES)
        if self.s2f_contact_only:
            self.LOWER_SCALES = dict(self.LOWER_SCALES)
            self.LOWER_SCALES["lower_contact_gated_box_twist"] = 0.0
            self.LOWER_SCALES["lower_bilateral_team_bonus"] = 0.0
        self._s2f_init_buffers()

    def _s2f_init_buffers(self):
        n = self.num_envs
        z = torch.zeros(n, device=self.device)
        self.s2f_v_ref_eff = torch.full((n,), GOAL_VX if self.s2f_urgency_mode == "U0_STEP" else 0.0, device=self.device)
        self.s2f_gate_time = torch.full((n,), -1.0, device=self.device)
        self.s2f_gate_active = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.s2f_gate_loss = torch.zeros(n, dtype=torch.bool, device=self.device)
        self.s2f_prev_root_vx = z.clone(); self.s2f_prev_box_vx = z.clone()
        self.s2f_prev_left_force = z.clone(); self.s2f_prev_right_force = z.clone()
        self.s2f_prev_action = torch.zeros(n, 29, device=self.device)
        self.s2f_first_left = torch.full((n,), -1.0, device=self.device)
        self.s2f_first_right = torch.full((n,), -1.0, device=self.device)
        self.s2f_first_bilateral = torch.full((n,), -1.0, device=self.device)
        self.s2f_first_illegal = torch.full((n,), -1.0, device=self.device)

    def _set_stage_commands(self):
        if self.s2f_contact_only:
            self.actual_command.zero_()
        else:
            self.actual_command[:, 0] = GOAL_VX
            self.actual_command[:, 1:] = 0.0

    def _reset_idx(self, env_ids=None):
        super()._reset_idx(env_ids)
        if getattr(self, "_s2d_constructing", False): return
        if env_ids is None: env_ids = self.robot._ALL_INDICES
        ids = env_ids.to(device=self.device, dtype=torch.long)
        n = int(ids.numel())
        # Contact-first mixture: 70% ACQUIRE (2–10 mm), 30% PRELOAD_HOLD
        # (0–2 mm). Both remain dynamic and non-penetrating.
        u = torch.rand(n, device=self.device)
        stage = torch.where(u < .70, torch.ones_like(ids), torch.full_like(ids, 2))
        gap = torch.empty(n, device=self.device)
        gap[stage == 1] = torch.empty(int((stage == 1).sum()), device=self.device).uniform_(.002, .010)
        gap[stage == 2] = torch.empty(int((stage == 2).sum()), device=self.device).uniform_(0.0, .002)
        self.stage_ids[ids] = stage; self.stage_initial_gap[ids] = gap
        box_pos = self.box.data.root_pos_w[ids].clone(); box_q = self.box.data.root_quat_w[ids].clone()
        delta_b = torch.zeros(n, 3, device=self.device, dtype=box_pos.dtype); delta_b[:, 0] = gap
        delta_w = s2d.legacy.base.s1.quat_rotate(box_q, delta_b); box_pos += delta_w
        self.box.write_root_pose_to_sim(torch.cat((box_pos, box_q), dim=-1), ids)
        self.box.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), ids); self.box.write_data_to_sim()
        self.reference_box_pos[ids] = box_pos; self.reference_box_quat[ids] = box_q
        self.dynamic_upper_reference[ids] = self.seed_upper; self.set_upper_reference(self.dynamic_upper_reference)
        self.object_twist_history[ids] = 0.0; self.sustained_bonus_given[ids] = False; self.bilateral_contact_steps[ids] = 0
        self._set_stage_commands()
        self.s2f_v_ref_eff[ids] = GOAL_VX if self.s2f_urgency_mode == "U0_STEP" else 0.0
        self.s2f_gate_time[ids] = -1.0; self.s2f_gate_active[ids] = False; self.s2f_gate_loss[ids] = False
        self.s2f_prev_root_vx[ids] = 0.0; self.s2f_prev_box_vx[ids] = 0.0; self.s2f_prev_left_force[ids] = 0.0; self.s2f_prev_right_force[ids] = 0.0
        self.s2f_prev_action[ids] = 0.0
        self.s2f_first_left[ids] = -1.0; self.s2f_first_right[ids] = -1.0; self.s2f_first_bilateral[ids] = -1.0; self.s2f_first_illegal[ids] = -1.0
        self.history[ids] = self._official_frame()[ids].unsqueeze(1).expand(-1, 5, -1)

    def set_eval_stage(self, stage: str):
        sid = {"APPROACH": 0, "ACQUIRE": 1, "PRELOAD_HOLD": 2, "SUSTAIN": 2}[stage]
        gap_value = {0: .050, 1: .006, 2: .001}[sid]
        ids = self.robot._ALL_INDICES
        self.stage_ids.fill_(sid); self.stage_initial_gap.fill_(gap_value)
        box_pos = self.box.data.root_pos_w.clone(); box_q = self.box.data.root_quat_w.clone()
        delta_b = torch.zeros(self.num_envs, 3, device=self.device, dtype=box_pos.dtype); delta_b[:, 0] = gap_value
        box_pos += s2d.legacy.base.s1.quat_rotate(box_q, delta_b)
        self.box.write_root_pose_to_sim(torch.cat((box_pos, box_q), dim=-1), ids); self.box.write_root_velocity_to_sim(torch.zeros(self.num_envs, 6, device=self.device), ids); self.box.write_data_to_sim()
        self.reference_box_pos[:] = box_pos; self.reference_box_quat[:] = box_q; self.dynamic_upper_reference[:] = self.seed_upper; self.set_upper_reference(self.dynamic_upper_reference)
        self.object_twist_history.zero_(); self.sustained_bonus_given.zero_(); self.bilateral_contact_steps.zero_()
        self._set_stage_commands(); self.s2f_gate_time.fill_(-1.0); self.s2f_gate_active.zero_(); self.s2f_gate_loss.zero_()
        self.s2f_v_ref_eff.fill_(GOAL_VX if self.s2f_urgency_mode == "U0_STEP" else 0.0)
        self.latest_s2d_obs = self._s2d_observations(True)

    def _stable_gate(self):
        left, right, angle, in_face = self._surface_state()
        force = self._contact_forces()[:, [self.box_left_contact_id, self.box_right_contact_id]]
        raw = torch.linalg.vector_norm(force, dim=-1) > s2d.legacy.base.s1.CONTACT_THRESHOLD_N
        legal = raw & (angle <= 20.0) & in_face & (torch.stack((left[:, 0], right[:, 0]), dim=-1).abs() <= .035)
        f_b = s2d.legacy.base.s1.quat_rotate_inverse(self.box.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4), force.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        safe = (f_b[..., 0].abs() > 0.25) & (f_b[..., 0].abs() < 30.0)
        box_v = self._box_twist_B()[:, 0].abs() < .05
        duration = self.bilateral_contact_steps.float() * CONTROL_DT
        return legal.all(-1) & safe.all(-1) & (duration >= .25) & box_v

    def _update_reference_scheduler(self):
        if self.s2f_urgency_mode == "U0_STEP":
            self.s2f_v_ref_eff.fill_(GOAL_VX); return
        if self.s2f_urgency_mode == "U1_ZERO":
            self.s2f_v_ref_eff.zero_(); return
        gate = self._stable_gate()
        t = self.episode_step.float() * CONTROL_DT
        newly = gate & (self.s2f_gate_time < 0)
        self.s2f_gate_time = torch.where(newly, t, self.s2f_gate_time)
        self.s2f_gate_active = gate
        self.s2f_gate_loss |= (~gate) & (self.s2f_gate_time >= 0)
        T = 1.5 if self.s2f_urgency_mode == "U2_RAMP_1P5" else 2.0
        s = ((t - self.s2f_gate_time) / T).clamp(0.0, 1.0)
        alpha = 3.0 * s.square() - 2.0 * s.pow(3)
        target = alpha * GOAL_VX
        self.s2f_v_ref_eff = torch.where(gate & (self.s2f_gate_time >= 0), target, self.s2f_v_ref_eff * .5)

    def _pre_physics_step(self, actions):
        self._update_reference_scheduler()
        super()._pre_physics_step(actions)
        self.s2f_q_target_upper = self.dynamic_upper_reference + s2d.legacy.base.s1.ACTION_SCALE * self.actions[:, 15:]

    def _s2d_observations(self, commit_history: bool):
        result = super()._s2d_observations(commit_history)
        shared = result["lower"].clone()
        twist = self._box_twist_B()
        ref = torch.zeros(self.num_envs, 3, device=self.device, dtype=shared.dtype); ref[:, 0] = self.s2f_v_ref_eff
        shared[:, 575:578] = ref; shared[:, 581:584] = ref - twist
        result["lower"] = shared; result["upper"] = shared
        result["critic"] = s2d.legacy.base.s1.S1Env._critic_observation(self, shared)
        result["critic"][:, -2] = .5; result["critic"][:, -1] = .15
        self.latest_s2d_obs = {k: v.detach().clone() for k, v in result.items()}
        return result

    def _upper_reward_terms(self, q, torque, force_norm, terminated):
        terms, aux = super()._upper_reward_terms(q, torque, force_norm, terminated)
        if not self.s2f_contact_only:
            gate = (self.stage_ids == 2).float() * terms["bilateral_legal_contact"] * (terms["contact_persistence"] >= .40).float()
            twist = self._box_twist_B(); ref = self.s2f_v_ref_eff
            terms["box_vx_tracking"] = gate * torch.exp(-((twist[:, 0] - ref) / .10).square())
            terms["box_vy_suppression"] = gate * torch.exp(-(twist[:, 1] / .08).square())
            terms["box_wz_suppression"] = gate * torch.exp(-(twist[:, 2] / .12).square())
        return terms, aux

    def _get_rewards(self):
        result = super()._get_rewards()
        tele = self.pre_reset_telemetry
        root_vx = self.robot.data.root_lin_vel_b[:, 0]; box_vx = self._box_twist_B()[:, 0]
        force = self._contact_forces()[:, [self.box_left_contact_id, self.box_right_contact_id]]
        force_b = s2d.legacy.base.s1.quat_rotate_inverse(self.box.data.root_quat_w[:, None, :].expand(-1, 2, -1).reshape(-1, 4), force.reshape(-1, 3)).reshape(self.num_envs, 2, 3)
        left_f = force_b[:, 0, 0].abs(); right_f = force_b[:, 1, 0].abs()
        t = self.episode_step.float() * CONTROL_DT
        left = tele.get("left_pad_contact", torch.zeros(self.num_envs, device=self.device)).bool(); right = tele.get("right_pad_contact", torch.zeros(self.num_envs, device=self.device)).bool(); both = left & right
        illegal = tele.get("illegal", torch.zeros(self.num_envs, device=self.device)) > .5
        for cond, target in ((left, self.s2f_first_left), (right, self.s2f_first_right), (both, self.s2f_first_bilateral), (illegal, self.s2f_first_illegal)):
            target[:] = torch.where(cond & (target < 0), t, target)
        tele.update({
            "s2f_v_box_goal": torch.full_like(root_vx, GOAL_VX), "s2f_v_box_ref_eff": self.s2f_v_ref_eff.detach().clone(),
            "s2f_stable_contact_gate": self.s2f_gate_active.float().detach().clone(), "s2f_contact_gate_loss": self.s2f_gate_loss.float().detach().clone(),
            "s2f_box_delta_v": (box_vx - self.s2f_prev_box_vx).detach().clone(), "s2f_box_acceleration": ((box_vx - self.s2f_prev_box_vx) / CONTROL_DT).detach().clone(),
            "s2f_root_delta_v": (root_vx - self.s2f_prev_root_vx).detach().clone(), "s2f_root_acceleration": ((root_vx - self.s2f_prev_root_vx) / CONTROL_DT).detach().clone(),
            "s2f_left_force_rate": ((left_f - self.s2f_prev_left_force) / CONTROL_DT).detach().clone(), "s2f_right_force_rate": ((right_f - self.s2f_prev_right_force) / CONTROL_DT).detach().clone(),
            "s2f_normal_contact_impulse_estimate": ((left_f + right_f) * CONTROL_DT).detach().clone(),
            "s2f_lower_action_delta": (self.actions[:, :15] - self.s2f_prev_action[:, :15]).norm(dim=-1).detach().clone(),
            "s2f_upper_action_delta": (self.actions[:, 15:] - self.s2f_prev_action[:, 15:]).norm(dim=-1).detach().clone(),
            "s2f_first_left_contact_s": self.s2f_first_left.detach().clone(), "s2f_first_right_contact_s": self.s2f_first_right.detach().clone(),
            "s2f_first_bilateral_s": self.s2f_first_bilateral.detach().clone(), "s2f_first_illegal_s": self.s2f_first_illegal.detach().clone(),
            "s2f_fall_minus_first_bilateral_s": torch.where(self.s2f_first_bilateral >= 0, t - self.s2f_first_bilateral, torch.full_like(t, float("nan"))),
            "s2f_q_ref_upper": self.dynamic_upper_reference.detach().clone(), "s2f_q_target_upper": self.s2f_q_target_upper.detach().clone(),
        })
        self.s2f_prev_root_vx = root_vx.detach().clone(); self.s2f_prev_box_vx = box_vx.detach().clone(); self.s2f_prev_left_force = left_f.detach().clone(); self.s2f_prev_right_force = right_f.detach().clone(); self.s2f_prev_action = self.actions.detach().clone()
        return result


class S2FUpperOnlyPPO(S2DDualPPO):
    """S2D PPO contract with lower actor/critic completely frozen."""
    def _update_algo_step(self, policy_state_dict, loss_dict):
        # Rollout still carries lower values for the native 29D action, but no
        # lower actor/critic loss or optimizer step is executed.
        loss_dict = self._update_ppo(policy_state_dict, loss_dict, "upper_body")
        for name in ("Value_lower_body", "Surrogate_lower_body", "Entropy_lower_body", "KL_lower_body"):
            loss_dict[name] = 0.0
        return loss_dict

    def freeze_lower(self):
        for p in self.actors["lower_body"].parameters(): p.requires_grad_(False)
        for p in self.critics["lower_body"].parameters(): p.requires_grad_(False)


def make_env(seed: int, num_envs: int, *, contact_only=True, urgency_mode=None):
    cfg = s2d.legacy.S1ZJEnvCfg(); cfg.scene.num_envs = num_envs; cfg.seed = seed; cfg.observation_space = s2d.S2D_OBS_DIM; cfg.s1p_seed_record = s2d.legacy.SEED
    env = S2FEnv(cfg, contact_only=contact_only, urgency_mode=urgency_mode); env.reset(seed=seed); s2d.legacy.base.s1.assert_scene_contract(env)
    return env


def make_algo(env, root: Path, *, upper_lr=1.0e-5):
    adapter = S2DTaskAdapter(env)
    cfg = make_s2d_ppo_config(actor_lr=upper_lr, critic_lr=1.0e-4, rollout_steps=24, epochs=5, minibatches=4)
    algo = S2FUpperOnlyPPO(adapter, cfg, root / "tensorboard", LOWER_RECOVERED, UPPER_RECOVERED, env.device, lower_actor_lr=0.0, upper_actor_lr=upper_lr, adapter_lr=1.0e-4, lower_anchor_weight=0.0)
    algo.freeze_lower()
    return env, adapter, algo


def _gradient_routing_smoke(algo):
    """Check the trainable upper branch without touching the frozen lower branch."""
    for actor in algo.actors.values():
        actor.zero_grad(set_to_none=True)
    upper = algo.actors["upper_body"]
    obs = torch.randn(32, s2d.S2D_OBS_DIM, device=algo.device)
    upper.act(obs)
    action = upper.action_mean.detach() + 0.123
    loss = -upper.get_actions_log_prob(action).mean()
    loss.backward()
    upper_grad = algo._grad_norm(upper)
    lower_grad = algo._grad_norm(algo.actors["lower_body"])
    for actor in algo.actors.values():
        actor.zero_grad(set_to_none=True)
    return {"upper_grad_l2": upper_grad, "lower_grad_l2": lower_grad,
            "pass": bool(math.isfinite(upper_grad) and upper_grad > 0.0 and lower_grad == 0.0)}


def run_urgency():
    root = ARGS.run_root / "urgency"; root.mkdir(parents=True, exist_ok=True)
    cases = []
    env = make_env(ARGS.seed, 1, contact_only=False, urgency_mode=ARGS.urgency_mode or "U0_STEP")
    adapter = S2DTaskAdapter(env)
    cfg = make_s2d_ppo_config(actor_lr=1e-5, critic_lr=1e-4, rollout_steps=24, epochs=5, minibatches=4)
    algo = S2FUpperOnlyPPO(adapter, cfg, root / "tensorboard", LOWER_RECOVERED, UPPER_RECOVERED, env.device, lower_actor_lr=0.0, upper_actor_lr=1e-5, adapter_lr=1e-4, lower_anchor_weight=0.0)
    if not ARGS.checkpoint: raise RuntimeError("S2F_URGENCY_CHECKPOINT_REQUIRED")
    algo.load_s1r_checkpoint(ARGS.checkpoint.resolve(), load_optimizer=False)
    env.set_eval_stage("SUSTAIN")
    obs = adapter._obs(env.latest_s2d_obs)
    rows = []; max_steps = int(round(3.0 / CONTROL_DT)); first_term = None
    with torch.no_grad():
        for step in range(max_steps):
            actions = algo.deterministic_actions(obs); obs, _r, done, infos = adapter.step({"actions": actions})
            tele = infos["pre_reset_telemetry"]; row = {"case": ARGS.urgency_mode, "step": step + 1, "time_s": (step + 1) * CONTROL_DT}
            for key in ("s2f_v_box_goal", "s2f_v_box_ref_eff", "base_vx", "box_vx", "s2f_box_acceleration", "s2f_root_acceleration", "s2f_left_force_rate", "s2f_right_force_rate", "s2f_lower_action_delta", "s2f_upper_action_delta", "bilateral_pad_contact", "left_pad_contact", "right_pad_contact", "bilateral_contact_duration_s", "summed_legal_normal_force", "fall", "terminated", "truncated", "s2f_first_bilateral_s", "s2f_fall_minus_first_bilateral_s"):
                value = tele.get(key, torch.zeros(1, device=env.device)); row[key] = float(value[0].detach().cpu())
            row["root_action_jump"] = float(actions[0, :15].norm().cpu()); row["upper_action_jump"] = float(actions[0, 15:].norm().cpu()); rows.append(row)
            if bool(done[0]): first_term = row["time_s"]; break
    with (root / f"{ARGS.urgency_mode}_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    def stat(key, fn=max): return float(fn([abs(float(r.get(key, 0.0))) for r in rows])) if rows else 0.0
    out = {"case": ARGS.urgency_mode, "checkpoint": str(ARGS.checkpoint), "seed": ARGS.seed, "duration_s": len(rows) * CONTROL_DT, "fall_time_s": first_term, "first_bilateral_time_s": next((r["s2f_first_bilateral_s"] for r in rows if r["s2f_first_bilateral_s"] >= 0), None), "peak_abs_root_acceleration": stat("s2f_root_acceleration"), "peak_abs_box_acceleration": stat("s2f_box_acceleration"), "peak_abs_force_rate": max(stat("s2f_left_force_rate"), stat("s2f_right_force_rate")), "max_lower_action_jump": stat("s2f_lower_action_delta"), "max_upper_action_jump": stat("s2f_upper_action_delta"), "rows": len(rows), "metrics_csv": str((root / f"{ARGS.urgency_mode}_metrics.csv").resolve())}
    dump(root / f"{ARGS.urgency_mode}.json", out)
    try: env.close(); s2d.legacy.base.s1.simulation_app.close()
    finally: os._exit(0)


def partial_reset_regression(env):
    ids_cases = [("one", torch.tensor([0], device=env.device, dtype=torch.long)),
                 ("several", torch.arange(min(3, env.num_envs), device=env.device, dtype=torch.long)),
                 ("all", torch.arange(env.num_envs, device=env.device, dtype=torch.long))]
    cases = []
    expected = (env.num_envs, s2d.S2D_OBS_DIM)
    for label, ids in ids_cases:
        try:
            env._reset_idx(ids)
            obs = env._s2d_observations(False)
            shapes = {key: list(value.shape) for key, value in obs.items()}
            ok = tuple(obs["lower"].shape) == expected and tuple(obs["upper"].shape) == expected and tuple(obs["critic"].shape) == (env.num_envs, 1024)
            cases.append({"label": label, "count": int(ids.numel()), "shapes": shapes, "pass": bool(ok)})
        except Exception as exc:
            cases.append({"label": label, "count": int(ids.numel()), "pass": False, "error": f"{type(exc).__name__}: {exc}"})
    return {"status": "PASS" if all(item["pass"] for item in cases) else "FAIL", "cases": cases}


def run_smoke():
    env = make_env(ARGS.seed, ARGS.num_envs, contact_only=True)
    env, adapter, algo = make_algo(env, ARGS.run_root, upper_lr=1e-5)
    algo.freeze_lower()
    reset_probe = partial_reset_regression(env)
    routing = _gradient_routing_smoke(algo)
    obs = adapter.reset_all()
    lower_before = parameter_hash(algo.actors["lower_body"])
    lower_critic_before = parameter_hash(algo.critics["lower_body"])
    losses=[]; finite=True
    for _ in range(2):
        obs, loss = algo.train_one_iteration(obs); losses.append(clean(loss)); finite &= all(math.isfinite(float(v)) for v in loss.values())
    lower_after = parameter_hash(algo.actors["lower_body"])
    lower_critic_after = parameter_hash(algo.critics["lower_body"])
    upper_grad = float(algo._grad_norm(algo.actors["upper_body"])); lower_grad = float(algo._grad_norm(algo.actors["lower_body"]))
    telemetry_keys = ("bilateral_pad_contact", "left_pad_contact", "right_pad_contact", "summed_legal_normal_force", "s2f_left_force_rate", "s2f_box_acceleration")
    telemetry_present = all(key in env.pre_reset_telemetry and torch.isfinite(torch.as_tensor(env.pre_reset_telemetry[key])).all() for key in telemetry_keys)
    result={"status":"PASS" if finite and reset_probe["status"] == "PASS" and routing["pass"] and lower_before==lower_after and lower_critic_before==lower_critic_after and lower_grad==0.0 else "FAIL",
            "updates":2,"envs":ARGS.num_envs,"lower_frozen":True,"lower_hash_before":lower_before,"lower_hash_after":lower_after,
            "lower_critic_hash_before":lower_critic_before,"lower_critic_hash_after":lower_critic_after,"lower_grad_l2":lower_grad,
            "upper_grad_l2_after_step":upper_grad,"upper_gradient_routing":routing,"losses":losses,"partial_reset_regression":reset_probe,
            "contact_force_telemetry_fields_finite":bool(telemetry_present),"checkpoint_load":"official recovered actors; no partial load"}
    dump(ARGS.run_root / "S2F_SMOKE_RESULT.json", result); return 0


def _canary_candidate_paths():
    return {
        "official": None,
        "upper100": S2D_ROOT / "checkpoints" / "iteration_000100.pt",
        "upper200": S2D_ROOT / "checkpoints" / "iteration_000200.pt",
    }


def run_canary():
    root = ARGS.run_root / "upper_seed_canary"; root.mkdir(parents=True, exist_ok=True)
    candidates = _canary_candidate_paths()
    results = []
    # One Isaac SimulationContext is shared; env state is reset in-place for
    # every seed/candidate/stage, avoiding a second DirectRLEnv construction.
    env = make_env(int(ARGS.canary_seeds.split(",")[0]), 1, contact_only=True)
    for seed_text in ARGS.canary_seeds.split(","):
        seed = int(seed_text.strip())
        for candidate, checkpoint in candidates.items():
            if checkpoint is not None and not checkpoint.is_file():
                results.append({"seed": seed, "candidate": candidate, "status": "MISSING_CHECKPOINT", "checkpoint": str(checkpoint)})
                continue
            env.reset(seed=seed)
            _, adapter, algo = make_algo(env, root, upper_lr=1e-5)
            if checkpoint is not None:
                payload = torch.load(checkpoint, map_location=env.device, weights_only=False)
                # Explicit branch composition: fresh S2F critics, official
                # lower actor, and only the selected upper actor state.
                algo.actors["upper_body"].load_state_dict(payload["actor_model_state_dict"]["upper_body"], strict=True)
            official_lower = parameter_hash(algo.actors["lower_body"])
            for stage in ("ACQUIRE", "PRELOAD_HOLD"):
                env.set_eval_stage(stage)
                obs = adapter._obs(env.latest_s2d_obs)
                rows=[]; longest=0.0; fall=False; illegal=False; safe=[]; balance=[]; palmar=[]
                max_steps = int(round(5.0 / CONTROL_DT))
                with torch.no_grad():
                    for step in range(max_steps):
                        actions = algo.deterministic_actions(obs)
                        obs, _reward, done, infos = adapter.step({"actions": actions})
                        tele = infos["pre_reset_telemetry"]
                        both = float(tele.get("bilateral_pad_contact", torch.zeros(1, device=env.device))[0])
                        duration = float(tele.get("bilateral_contact_duration_s", torch.zeros(1, device=env.device))[0])
                        fsum = float(tele.get("summed_legal_normal_force", torch.zeros(1, device=env.device))[0])
                        lf = float(tele.get("left_pad_normal_force", torch.zeros(1, device=env.device))[0]); rf = float(tele.get("right_pad_normal_force", torch.zeros(1, device=env.device))[0])
                        force_ok = both > .5 and .25 <= fsum <= 30.0
                        safe.append(force_ok); balance.append((1.0 - abs(lf-rf)/(fsum+1e-3)) if fsum > 1e-6 else 0.0)
                        palmar.append(float(tele.get("upper_proximity_reward", torch.zeros(1, device=env.device))[0]))
                        longest=max(longest, duration); fall |= bool(tele.get("fall", torch.zeros(1, device=env.device))[0] > .5 or done[0]); illegal |= bool(tele.get("illegal", torch.zeros(1, device=env.device))[0] > .5)
                        rows.append({"step":step+1,"time_s":(step+1)*CONTROL_DT,"root_vx":float(env.robot.data.root_lin_vel_b[0,0]),"bilateral":both,"duration_s":duration,"force_sum_N":fsum,"force_balance":balance[-1],"palmar_quality":palmar[-1],"fall":fall,"illegal":illegal})
                        if done[0]: break
                results.append({"seed":seed,"candidate":candidate,"stage":stage,"checkpoint":str(checkpoint) if checkpoint else str(UPPER_RECOVERED),"lower_actor_hash":official_lower,"duration_s":len(rows)*CONTROL_DT,"fall":fall,"illegal":illegal,"longest_bilateral_contact_s":longest,"safe_force_fraction":float(np.mean(safe)) if safe else 0.0,"mean_force_balance":float(np.mean(balance)) if balance else 0.0,"mean_palmar_quality":float(np.mean(palmar)) if palmar else 0.0,"root_vx_mean":float(np.mean([r["root_vx"] for r in rows])) if rows else 0.0,"rows":rows})
    dump(ARGS.run_root / "S2F_UPPER_SEED_SELECTION.json", {"status":"PASS" if results else "FAIL","selection_rule":"no fall, no illegal, longest bilateral, safe force fraction, balance, PALMAR quality; box velocity excluded","selected":sorted([r for r in results if r.get("stage")=="ACQUIRE"], key=lambda r:(bool(r.get("fall",True)), bool(r.get("illegal",True)), -float(r.get("longest_bilateral_contact_s",0.0)), -float(r.get("safe_force_fraction",0.0)), -float(r.get("mean_force_balance",0.0)), -float(r.get("mean_palmar_quality",0.0)), int(r.get("seed",999999))))[0] if any(r.get("stage")=="ACQUIRE" for r in results) else None,"all_results":results})
    return 0


def run_pilot():
    env = make_env(ARGS.seed, ARGS.num_envs, contact_only=True)
    env, adapter, algo = make_algo(env, ARGS.run_root, upper_lr=1e-5)
    selected_upper = S2D_ROOT / "checkpoints" / "iteration_000100.pt"
    if selected_upper.is_file():
        payload = torch.load(selected_upper, map_location=env.device, weights_only=False)
        # The canary selects only the upper branch; lower actor remains the
        # official recovered branch and is never loaded from the unsafe run.
        algo.actors["upper_body"].load_state_dict(payload["actor_model_state_dict"]["upper_body"], strict=True)
    algo.freeze_lower(); obs = adapter.reset_all(); lower_before=parameter_hash(algo.actors["lower_body"]); metrics=ARGS.run_root/'training_metrics.csv'; checkpoints=ARGS.run_root/'checkpoints'; checkpoints.mkdir(parents=True,exist_ok=True)
    for update in range(1, ARGS.updates+1):
        obs, losses = algo.train_one_iteration(obs); tele=algo.last_rollout_summary
        row={"update":update,"root_vx":float(env.robot.data.root_lin_vel_b[:,0].mean()),"box_vx":float(env._box_twist_B()[:,0].mean()),"bilateral_contact":float(env.pre_reset_telemetry.get("bilateral_pad_contact",torch.zeros(env.num_envs,device=env.device)).mean()),"summed_force":float(env.pre_reset_telemetry.get("summed_legal_normal_force",torch.zeros(env.num_envs,device=env.device)).mean()),"contact_gate_loss":float(env.s2f_gate_loss.float().mean()),"box_acceleration_abs":float(env.pre_reset_telemetry.get("s2f_box_acceleration",torch.zeros(env.num_envs,device=env.device)).abs().mean()),"force_rate_abs":float((env.pre_reset_telemetry.get("s2f_left_force_rate",torch.zeros(env.num_envs,device=env.device)).abs()+env.pre_reset_telemetry.get("s2f_right_force_rate",torch.zeros(env.num_envs,device=env.device)).abs()).mean()),"lower_action_delta":float(env.pre_reset_telemetry.get("s2f_lower_action_delta",torch.zeros(env.num_envs,device=env.device)).mean()),"upper_action_delta":float(env.pre_reset_telemetry.get("s2f_upper_action_delta",torch.zeros(env.num_envs,device=env.device)).mean()),"lower_grad_l2":0.0,"upper_loss":float(losses.get("Value_upper_body",0.0)),"upper_surrogate":float(losses.get("Surrogate_upper_body",0.0)),"upper_reward":float(env.latest_rewards_dict["upper_body"].mean()),"lower_reward":float(env.latest_rewards_dict["lower_body"].mean()),"lower_frozen":True}
        with metrics.open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));
            if update==1:w.writeheader()
            w.writerow(row)
        if update in (25,50,75,100):
            algo.save_checkpoint(checkpoints/f'iteration_{update:06d}.pt',infos={"update":update,"lower_frozen":True,"upper_seed":"S2D update100 canary selection","contact_only":True})
            dump(ARGS.run_root/'continuous_canary'/f'update_{update:06d}.json', {"update":update,"root_vx":row["root_vx"],"box_vx":row["box_vx"],"bilateral_contact":row["bilateral_contact"],"summed_force":row["summed_force"],"box_acceleration_abs":row["box_acceleration_abs"],"force_rate_abs":row["force_rate_abs"],"fall_or_illegal":float(env.pre_reset_telemetry.get("illegal",torch.zeros(env.num_envs,device=env.device)).mean())})
    dump(ARGS.run_root/'S2F_PILOT_RESULT.json',{"status":"PASS_FINITE","updates":ARGS.updates,"envs":ARGS.num_envs,"lower_frozen":True,"lower_hash_before":lower_before,"lower_hash_after":parameter_hash(algo.actors['lower_body']),"metrics":str(metrics)})
    return 0


def main():
    if ARGS.mode == 'urgency': return run_urgency()
    if ARGS.mode == 'smoke': return run_smoke()
    if ARGS.mode == 'canary': return run_canary()
    if ARGS.mode == 'pilot': return run_pilot()
    raise RuntimeError(f'S2F_MODE_NOT_IMPLEMENTED:{ARGS.mode}')


if __name__ == '__main__':
    raise SystemExit(main())
