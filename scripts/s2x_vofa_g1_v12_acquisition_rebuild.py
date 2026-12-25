#!/usr/bin/env python3
"""S2X VOFA-G1 V12 acquisition rebuild.

This file is intentionally a new wrapper; V11 and all of its run roots remain
untouched.  It reuses the audited simulator/lifecycle from V11/V9 and changes
only the acquisition-stage interface:

* physical ``vx = .7 * relu(raw_vx)`` (no 0 -> .30 discontinuity),
* fresh actor output bias for an approximately .30 m/s initial command,
* upper eight residuals are hard-frozen to zero in C0/Stage-1,
* pre-push shaping is a once-per-step, normalized distance/yaw progress rate,
* the C0 reset distribution and 30 s episode contract are explicit.

No V11 checkpoint is ever loaded.  ``--mode audit`` is simulator-free and
emits the source-level V11 tensor/reward audit requested by S2X V12.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
V11_PATH = REPO / "scripts/s2x_vofa_g1_v11_prepush.py"
RUN_DEFAULT = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v12_acquisition_rebuild_20260825")
CONTROL_DT = 0.02
EPISODE_SECONDS = 30.0
GAMMA = 0.995
ACTION_DIM = 11
UPPER_RESIDUAL_DIM = 8
PROX_IDX = (0, 1, 2, 3, 7, 8, 9, 10)
D_CONTACT = 1.0273992624769213
D_PRE = D_CONTACT + 0.15
W_PRE_DISTANCE = 0.5
W_PRE_YAW = 0.2
W_EFFECTIVE = 0.6


def _clean(value: Any):
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return _clean(value.detach().cpu().tolist())
    except Exception:
        pass
    if isinstance(value, np.ndarray):
        return _clean(value.tolist())
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_clean(v) for v in value]
    if isinstance(value, (float, np.floating)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (int, bool, np.integer)) or value is None or isinstance(value, str):
        return value
    return str(value)


def _write_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(payload), indent=2, sort_keys=True) + "\n")


def load_v11():
    spec = importlib.util.spec_from_file_location("s2x_v11_for_v12", V11_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("V12_V11_IMPORT_FAILED")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def v11_source_audit() -> dict[str, Any]:
    """Describe the *actual* V11 tensor path, not the intended contract.

    V11's V9 implementation performs no normalization in the concatenation
    helper.  Keeping that fact explicit prevents a V12 run from silently
    claiming the requested .1/.2 scales were already present.
    """
    fields = [
        ("base_linear_velocity_b", "env.robot.data.root_lin_vel_b", "robot-base", 3, 1.0, 0.1, "MISMATCH"),
        ("base_angular_velocity_b", "env.robot.data.root_ang_vel_b", "robot-base", 3, 1.0, 0.1, "MISMATCH"),
        ("projected_gravity_b", "env.robot.data.projected_gravity_b", "robot-base", 3, 1.0, 1.0, "EXACT"),
        ("previous_raw_high_level_action", "env.raw_high_action", "normalized-action", 11, 1.0, 1.0, "EXACT"),
        ("proximal_arm_q", "q[:,15:][:,PROX_IDX]", "joint/native", 8, 1.0, "relative nominal", "MISMATCH"),
        ("proximal_arm_dq", "dq[:,15:][:,PROX_IDX]", "joint/native", 8, 1.0, 0.1, "MISMATCH"),
        ("left_right_ee_object_relative_position_b", "quat_rotate_inverse(root_q,sphere-box_pos)", "robot-base", 6, 1.0, 1.0, "EXACT"),
        ("object_rotation_matrix_b", "R_root^T R_box", "robot-base", 9, 1.0, 1.0, "EXACT"),
        ("relative_goal_xy_b", "quat_rotate_inverse(root_q,goal-root_pos)[:,:2]", "robot-base", 2, 1.0, 0.2, "MISMATCH"),
    ]
    offsets = []
    cursor = 0
    for name, source, frame, dim, actual, requested, status in fields:
        offsets.append({"name": name, "source_tensor": source, "frame": frame,
                        "dim": dim, "offset": [cursor, cursor + dim],
                        "actual_scale": actual, "requested_scale": requested,
                        "status": status})
        cursor += dim
    reward = {
        "reach": {"formula": "harmonic_mean(exp(-d_i^2/2^2))", "weight": 1.25, "source": "V9"},
        "push": {"formula": "exp(-||goal-box||^2/10^2)", "weight": 2.5, "source": "V9"},
        "alignment": {"formula": "v9_alignment_raw (Eq.5 adaptation)", "weight": 2.0, "source": "V9"},
        "head_track": {"formula": "fixed G1 root/head-forward adaptation", "weight": 1.0, "source": "V10", "status": "G1_ADAPTATION"},
        "command_smoothness": {"formula": "2||delta_lower||^2 + .5||delta_upper||^2", "penalty_coef": 0.2, "source": "V9", "input": "PHYSICAL_COMMAND"},
        "object_balance": {"formula": "-0.5*tilt^2", "penalty_coef": 0.2, "source": "V9"},
        "upper_action": {"formula": "-0.5*||upper_delta||^2", "penalty_coef": 0.2, "source": "V9"},
        "v11_prepush": {"formula": "0.5*(gamma*Phi_next-Phi_prev)", "status": "RETIRED_IN_V12"},
    }
    return {
        "source": str(REPO / "scripts/s2x_vofa_g1_v9_paper_teacher.py"),
        "actor_dim": 53, "critic_dim": 67, "fields": offsets,
        "actual_v11_observation_scales": {"lin_vel": 1.0, "ang_vel": 1.0, "upper_q": 1.0, "upper_dq": 1.0, "goal_xy": 1.0},
        "requested_audit_scales": {"lin_vel": 0.1, "ang_vel": 0.1, "upper_q": "relative_nominal", "upper_dq": 0.1, "goal_xy": 0.2},
        "reward": reward,
        "runtime_batch_stats": "NOT_COLLECTED_IN_SIMULATOR_MODE_AUDIT",
        "note": "V11 source uses raw values for fields marked MISMATCH; V12 keeps this audit explicit and does not silently rewrite V11.",
    }


def write_audit(root: Path):
    payload = v11_source_audit()
    _write_json(root / "ACTUAL_V11_TENSOR_AND_REWARD_AUDIT.json", payload)
    (root / "ACTUAL_V11_TENSOR_AND_REWARD_AUDIT.md").write_text(
        "# Actual V11 tensor/reward audit\n\n" + json.dumps(_clean(payload), indent=2) + "\n"
    )
    return payload


class _MaskedDistribution:
    """Normal for vx/wz and deterministic zero for vy/upper Stage-1 outputs."""
    def __init__(self, mean, log_std):
        import torch
        self.mean = mean
        self.std = log_std[:3].exp().expand_as(mean[..., :3])

    def sample(self):
        import torch
        out = torch.zeros_like(self.mean)
        out[..., 0] = self.mean[..., 0] + self.std[..., 0] * torch.randn_like(self.mean[..., 0])
        out[..., 2] = self.mean[..., 2] + self.std[..., 2] * torch.randn_like(self.mean[..., 2])
        # a_vy and upper residuals are hard zero in acquisition Stage-1
        return out

    def log_prob(self, action):
        import torch
        lp = torch.zeros_like(action)
        var = self.std.square()
        err = action[..., :3] - self.mean[..., :3]
        lp3 = -0.5 * (err.square() / var + 2.0 * self.std.log() + math.log(2.0 * math.pi))
        lp[..., 0] = lp3[..., 0]
        lp[..., 2] = lp3[..., 2]
        return lp

    def entropy(self):
        import torch
        out = torch.zeros_like(self.mean)
        out[..., 0] = 0.5 * (1.0 + math.log(2.0 * math.pi)) + self.std[..., 0].log()
        out[..., 2] = 0.5 * (1.0 + math.log(2.0 * math.pi)) + self.std[..., 2].log()
        return out


def make_v12_actor(v9):
    import torch

    class V12Actor(v9.V9Actor):
        """V9 shape retained; Stage-1 only exposes vx and wz to PPO."""
        def __init__(self):
            super().__init__()
            final = self.network[-1]
            with torch.no_grad():
                final.weight[0].mul_(0.01)
                final.bias[0].fill_(0.30 / 0.70)
                final.weight[1].zero_(); final.bias[1].zero_()
                final.weight[2].zero_(); final.bias[2].zero_()
                final.weight[3:].zero_(); final.bias[3:].zero_()
                self.log_std[1].fill_(-20.0)
                self.log_std[3:].fill_(-20.0)
            # Keep the frozen rows zero even if a caller bypasses the manual
            # post-step mask.  Hidden layers remain trainable.
            mask_w = torch.zeros_like(final.weight); mask_w[0] = 1.; mask_w[2] = 1.
            mask_b = torch.zeros_like(final.bias); mask_b[0] = 1.; mask_b[2] = 1.
            mask_s = torch.zeros_like(self.log_std); mask_s[0] = 1.; mask_s[2] = 1.
            final.weight.register_hook(lambda g: g * mask_w.to(g.device))
            final.bias.register_hook(lambda g: g * mask_b.to(g.device))
            self.log_std.register_hook(lambda g: g * mask_s.to(g.device))

        def freeze_stage1_rows(self):
            final = self.network[-1]
            with torch.no_grad():
                final.weight[1].zero_(); final.bias[1].zero_()
                final.weight[3:].zero_(); final.bias[3:].zero_()
                self.log_std[1].fill_(-20.0); self.log_std[3:].fill_(-20.0)

        def forward(self, x):
            out = self.network(x)
            return torch.cat((out[..., :1], torch.zeros_like(out[..., 1:2]), out[..., 2:3], torch.zeros_like(out[..., 3:])), dim=-1)

        def distribution(self, x):
            return _MaskedDistribution(self(x), self.log_std)

        def deterministic(self, x):
            return self(x)

    return V12Actor()


def _v12_geometry(env):
    import torch
    root = env.robot.data.root_pos_w[:, :2]
    box = env.box.data.root_pos_w[:, :2]
    goal = env.v9_goal[:, :2]
    gvec = goal - box
    g = gvec / torch.linalg.vector_norm(gvec, dim=-1, keepdim=True).clamp_min(1e-8)
    ppre = box - float(D_PRE) * g
    d = torch.linalg.vector_norm(root - ppre, dim=-1)
    q = env.robot.data.root_quat_w
    w, x, y, z = q.unbind(-1)
    # Scalar-first quaternion yaw projection.
    fwd = torch.stack((1 - 2 * (y*y + z*z), 2 * (x*y + z*w)), dim=-1)
    fwd = fwd / torch.linalg.vector_norm(fwd, dim=-1, keepdim=True).clamp_min(1e-8)
    yaw = torch.acos((fwd * g).sum(-1).clamp(-1.0, 1.0))
    return d, yaw


def install_v12_adapter(env, v11):
    import torch
    env.cfg.episode_length_s = EPISODE_SECONDS
    env.v12_prev_d = torch.zeros(env.num_envs, device=env.device)
    env.v12_prev_abs_yaw = torch.zeros(env.num_envs, device=env.device)
    env.v12_prev_no_contact = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    base_reward = env._v11_base_reward  # V10/V9 reward, before V11 potential.
    original_reset = env._reset_idx

    def reset_v12(self, env_ids=None):
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        original_reset(ids)
        n = ids.numel()
        rng = self.v9_rng
        d = rng.uniform(1.8, 2.2, n)
        ang = rng.uniform(-math.radians(20.0), math.radians(20.0), n)
        gr = rng.uniform(2.5, 3.5, n)
        ga = rng.uniform(-math.radians(30.0), math.radians(30.0), n)
        self.v9_mass[ids] = 5.0; self.v9_friction[ids] = 0.15
        origins = self.scene.env_origins[ids]
        box_root = self.box.data.default_root_state[ids].clone()
        xy = torch.as_tensor(np.stack((d*np.cos(ang), d*np.sin(ang)), axis=-1), device=self.device, dtype=torch.float32)
        goal_xy = torch.as_tensor(np.stack((gr*np.cos(ga), gr*np.sin(ga)), axis=-1), device=self.device, dtype=torch.float32)
        box_root[:, :3] = origins + torch.cat((xy, torch.full((n, 1), .4, device=self.device)), dim=-1)
        box_root[:, 3:7] = box_root.new_tensor([1., 0., 0., 0.]); box_root[:, 7:] = 0.
        self.box.write_root_pose_to_sim(box_root[:, :7], ids)
        self.box.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), ids)
        self.v9_goal[ids] = origins + torch.cat((goal_xy, torch.full((n, 1), .4, device=self.device)), dim=-1)
        self.goal_world[ids] = self.v9_goal[ids]
        self.v9_set_load(ids)
        self.box.write_data_to_sim()
        dpre, yaw = _v12_geometry(self)
        self.v12_prev_d[ids] = dpre[ids]
        self.v12_prev_abs_yaw[ids] = yaw[ids]
        self.v12_prev_no_contact[ids] = True
        self.q_ref_upper[ids] = self.old_upper[ids]
        self.physical_high_action[ids] = 0.; self.raw_high_action[ids] = 0.; self.previous_physical_high_action[ids] = 0.

    def pre_v12(self, actions):
        if actions.shape[-1] != ACTION_DIM:
            raise RuntimeError(f"V12_ACTION_SHAPE:{tuple(actions.shape)}")
        raw = actions.float(); bounded = raw.clamp(-1.0, 1.0)
        # Stage-1 stores only effective channels in history/previous-action.
        effective_raw = torch.zeros_like(raw); effective_raw[:, 0] = bounded[:, 0]; effective_raw[:, 2] = bounded[:, 2]
        self.v9_previous_raw = self.raw_high_action.clone(); self.raw_high_action = effective_raw
        self.previous_physical_high_action = self.physical_high_action.clone(); self.v9_previous_physical = self.physical_high_action.clone()
        vx = 0.70 * torch.relu(bounded[:, 0])
        wz = (1.60 * bounded[:, 2]).clamp(-1.0, 1.0)
        self.command = torch.stack((vx, torch.zeros_like(vx), wz), dim=-1)
        delta = torch.zeros((self.num_envs, UPPER_RESIDUAL_DIM), device=self.device, dtype=raw.dtype)
        self.q_ref_upper = self.old_upper.clone()
        self.physical_high_action = torch.cat((self.command, delta), dim=-1)
        self.clip_fraction = (raw.abs() > 1.0).float().mean(-1)
        frame = self._native_frame()
        self.native_history = torch.roll(self.native_history, shifts=-1, dims=1); self.native_history[:, -1] = frame
        self.native_action = self.low_policy(self.native_history.reshape(self.num_envs, -1))
        target = self.default.unsqueeze(0).expand(self.num_envs, -1).clone()
        target[:, :15] = self.default[:15] + 0.25 * self.native_action[:, :15]
        target[:, 15:] = self.q_ref_upper + 0.25 * self.native_action[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]; self.v12_target = target

    def reward_v12(self):
        base = base_reward()
        d, yaw = _v12_geometry(self)
        met = self.latest_metrics
        no_contact = ~(met["left_contact"] | met["right_contact"])
        gate = no_contact & self.v12_prev_no_contact
        rd = ((self.v12_prev_d - d) / (0.30 * CONTROL_DT)).clamp(-1.0, 1.0)
        ry = ((self.v12_prev_abs_yaw - yaw.abs()) / (max(W_EFFECTIVE, .10) * CONTROL_DT)).clamp(-1.0, 1.0)
        rd = torch.where(gate, rd, torch.zeros_like(rd)); ry = torch.where(gate, ry, torch.zeros_like(ry))
        wd = W_PRE_DISTANCE * rd; wy = W_PRE_YAW * ry
        self.v12_prev_d = d.detach(); self.v12_prev_abs_yaw = yaw.abs().detach(); self.v12_prev_no_contact = no_contact.detach()
        self.latest_terms["pre_push_distance_progress_raw"] = rd
        self.latest_terms["pre_push_distance_progress_weighted"] = wd
        self.latest_terms["pre_push_yaw_progress_raw"] = ry
        self.latest_terms["pre_push_yaw_progress_weighted"] = wy
        self.latest_terms["pre_push_potential_delta"] = wd + wy
        self.latest_terms["pre_push_reward_weighted"] = wd + wy
        self.latest_terms["pre_push_d_m"] = d
        self.latest_terms["pre_push_yaw_err_rad"] = yaw
        self.latest_metrics["pre_push_distance"] = d
        self.latest_metrics["pre_push_yaw_error"] = yaw
        return base + CONTROL_DT * (wd + wy)

    env._reset_idx = types.MethodType(reset_v12, env)
    env._pre_physics_step = types.MethodType(pre_v12, env)
    env._get_rewards = types.MethodType(reward_v12, env)
    env.reset(seed=getattr(env, "v9_seed", None))
    return env


def build_env(args, mode, root, v11):
    # V11 builds the verified simulator/lifecycle and then we replace only its
    # command/reset/reward hooks.  No V11 checkpoint or actor is loaded.
    v10 = v11.load_v10()
    ns = types.SimpleNamespace(num_envs=(1 if mode == "eval" else args.num_envs), seed=args.seed, candidate="v11a")
    v9, v6, env = v11.build_env(ns, mode, root, v10)
    env._v12_v9 = v9
    env._v12_simulation_app = v6.simulation_app
    install_v12_adapter(env, v11)
    return env


def train(args):
    import torch
    from torch import optim
    v11 = load_v11(); root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    env = build_env(args, "train", root, v11)
    # The V11 builder gives us the simulator-independent contract module.
    v9 = env._v12_v9
    actor = make_v12_actor(v9).to(env.device)
    critic = v9.V9Critic().to(env.device)
    cfg = v9.V9PPOConfig()
    oa = optim.Adam(actor.parameters(), lr=cfg.actor_lr); oc = optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    obs, _ = env.reset(seed=args.seed)
    contract = {
        "campaign": "S2X_VOFA_G1_V12_ACQUISITION_REBUILD",
        "fresh_initialization": True, "old_checkpoint_restore": False,
        "stage": "C0_STAGE1_UPPER_FROZEN", "object_distance_m": [1.8, 2.2],
        "object_angle_deg": [-20, 20], "goal_radius_m": [2.5, 3.5], "goal_angle_deg": [-30, 30],
        "box_mass_kg": 5.0, "box_friction": 0.15, "episode_length_s": EPISODE_SECONDS,
        "ppo": cfg.as_dict(), "action": {"dim": 11, "mapping": "vx=.7*relu(a0); vy=0; wz=1.6*a2; upper_delta=0", "vx_bias": 0.30/0.70, "vx_last_row_weight_scale": .01},
        "upper_freeze": {"proximal_residual": 0.0, "wrist_reference": "OLD_SPHERE_REFERENCE", "stage": 1},
        "prepush_progress": {"distance_weight": W_PRE_DISTANCE, "yaw_weight": W_PRE_YAW, "D_contact_m": D_CONTACT, "D_pre_m": D_PRE, "sigma_not_used": True, "single_dt_factor": True},
        "low_level": "official G1 FALCON ONNX frozen; 50Hz; 5-frame history; 200Hz PD",
        "audit": v11_source_audit(),
    }
    start_update = 0
    if args.resume:
        # Exact V12 continuation only; legacy campaign checkpoints are rejected.
        resume_path = Path(args.resume).resolve()
        payload = torch.load(resume_path, map_location=env.device, weights_only=False)
        saved_contract = payload.get("contract", {})
        if saved_contract.get("campaign") != "S2X_VOFA_G1_V12_ACQUISITION_REBUILD":
            raise RuntimeError(f"refusing non-V12 checkpoint: {resume_path}")
        actor.load_state_dict(payload["actor"]); critic.load_state_dict(payload["critic"])
        if "optimizer_actor" not in payload or "optimizer_critic" not in payload:
            raise RuntimeError(f"checkpoint has no optimizer state for exact continuation: {resume_path}")
        oa.load_state_dict(payload["optimizer_actor"]); oc.load_state_dict(payload["optimizer_critic"])
        start_update = int(payload.get("update", 0))
        if start_update >= args.updates:
            raise RuntimeError(f"resume update {start_update} is not below requested final update {args.updates}")
        contract["fresh_initialization"] = False
        contract["continuation"] = {"resume_checkpoint": str(resume_path), "start_update": start_update, "final_update": args.updates}
    _write_json(root / "V12_CANDIDATE_CONTRACT.json", contract)
    audit_path = root / "ACTUAL_V11_TENSOR_AND_REWARD_AUDIT.json"
    if not audit_path.exists():
        _write_json(audit_path, contract["audit"])
    if not args.resume:
        torch.save({"update": 0, "actor": actor.state_dict(), "critic": critic.state_dict(), "contract": contract}, root / "checkpoint_update_0000.pt")
    metrics = root / "training_metrics.csv"

    def gae(rewards, dones, values, next_value):
        adv = torch.zeros_like(rewards); carry = torch.zeros_like(next_value)
        for t in reversed(range(rewards.shape[0])):
            mask = 1.0 - dones[t]; nxt = next_value if t == rewards.shape[0]-1 else values[t+1]
            carry = rewards[t] + cfg.gamma*nxt*mask - values[t] + cfg.gamma*cfg.gae_lambda*mask*carry; adv[t] = carry
        return adv, adv + values

    for update in range(start_update + 1, args.updates + 1):
        st = {k: [] for k in ("oa", "oc", "a", "lp", "v", "r", "d")}; sums = {}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                dist = actor.distribution(obs["policy"]); action = dist.sample(); lp = dist.log_prob(action).sum(-1)
                value = critic(obs["critic"]); nxt, reward, term, trunc, _ = env.step(action); done = (term | trunc).float()
                for k, x in (("oa", obs["policy"]), ("oc", obs["critic"]), ("a", action), ("lp", lp), ("v", value), ("r", reward), ("d", done)): st[k].append(x.detach().clone())
                for k, x in env.latest_terms.items():
                    if isinstance(x, torch.Tensor) and x.ndim == 1: sums.setdefault(k, []).append(float(x.mean()))
                obs = nxt
        with torch.no_grad(): nv = critic(obs["critic"])
        stack = {k: torch.stack(x) for k, x in st.items()}; adv, ret = gae(stack["r"], stack["d"], stack["v"], nv)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8); flat = {k: x.reshape((-1,) + x.shape[2:]) for k, x in stack.items()}; af = adv.reshape(-1); rf = ret.reshape(-1); n = af.numel(); last = {}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n, device=env.device).chunk(cfg.mini_batches):
                dist = actor.distribution(flat["oa"][idx]); ratio = (dist.log_prob(flat["a"][idx]).sum(-1) - flat["lp"][idx]).exp()
                surr = torch.minimum(ratio*af[idx], ratio.clamp(1-cfg.clip_param, 1+cfg.clip_param)*af[idx]); bound = torch.relu(actor(flat["oa"][idx]).abs()-1).square().mean(); la = -surr.mean() + bound
                lc = .5 * (critic(flat["oc"][idx]) - rf[idx]).square().mean()
                oa.zero_grad(set_to_none=True); la.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); oa.step(); actor.freeze_stage1_rows()
                oc.zero_grad(set_to_none=True); lc.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); oc.step()
                last = {"actor_loss": float(la.detach()), "critic_loss": float(lc.detach()), "actor_grad_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()), "critic_grad_finite": all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters())}
        row = {"update": update, "mean_reward": float(stack["r"].mean()), "pre_distance_progress": float(np.mean(sums.get("pre_push_distance_progress_raw", [0]))), "pre_yaw_progress": float(np.mean(sums.get("pre_push_yaw_progress_raw", [0]))), "pre_push_distance": float(np.mean(sums.get("pre_push_d_m", [0]))), "root_vx": float(env.latest_metrics["root_vx"].mean()), "physical_vx_mean": float(env.command[:, 0].mean()), "low_speed_fraction": float(((env.command[:, 0] > 0) & (env.command[:, 0] < 0.30)).float().mean()), "ee_distance": float((env.latest_metrics["left_distance"].mean()+env.latest_metrics["right_distance"].mean())/2), "bilateral_fraction": float(env.latest_metrics["bilateral_contact"].float().mean()), "illegal_rate": float((env.latest_metrics["illegal_force"] > 5.0).float().mean()), **last}
        with metrics.open("a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row));
            if f.tell() == 0: w.writeheader()
            w.writerow(_clean(row))
        if update % 10 == 0 or update == args.updates:
            torch.save({"update": update, "actor": actor.state_dict(), "critic": critic.state_dict(), "optimizer_actor": oa.state_dict(), "optimizer_critic": oc.state_dict(), "contract": contract}, root / f"checkpoint_update_{update:04d}.pt")
        print(json.dumps(_clean(row)), flush=True)
    _write_json(root / "V12_TRAIN_RESULT.json", {"status": "PASS", "updates": args.updates, "fresh_initialization": not bool(args.resume), "resumed_from": str(Path(args.resume).resolve()) if args.resume else None, "metrics": str(metrics)})
    env.close()
    if getattr(env, "_v12_simulation_app", None) is not None:
        env._v12_simulation_app.close()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("audit", "config", "train"), default="audit")
    p.add_argument("--run-root", type=Path, default=RUN_DEFAULT)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", type=Path, default=None)
    return p.parse_args()


def main():
    args = parse_args(); root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    if args.mode == "audit":
        print(json.dumps(_clean(write_audit(root)), indent=2)); return 0
    if args.mode == "config":
        payload = {"campaign": "S2X_VOFA_G1_V12_ACQUISITION_REBUILD", "stage1": "upper_frozen", "c0": {"object_distance": [1.8, 2.2], "object_angle_deg": [-20, 20], "goal_radius": [2.5, 3.5], "goal_angle_deg": [-30, 30], "mass_kg": 5.0, "friction": .15}, "episode_length_s": 30.0, "action": "vx=.7*relu(a0), vy=0, wz=1.6*a2, upper=0", "ppo": {"lr": 2e-5, "gamma": .995, "gae_lambda": .95, "horizon": 32, "epochs": 10, "minibatches": 4, "entropy": 0, "logstd": -2.9}, "fresh_initialization": True, "no_old_checkpoint_restore": True}
        _write_json(root / "V12_CONFIG.json", payload); print(json.dumps(payload, indent=2)); return 0
    train(args); return 0


if __name__ == "__main__":
    raise SystemExit(main())
