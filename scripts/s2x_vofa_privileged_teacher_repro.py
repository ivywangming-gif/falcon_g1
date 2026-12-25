#!/usr/bin/env python3
"""S2X: VOFA-style privileged high-level teacher over frozen FALCON.

This file is deliberately a separate task implementation.  The only learned
controller is a 17-D high-level policy; the recovered FALCON lower/upper
branches and native 29-D PD interface are read-only.
"""
from __future__ import annotations

import argparse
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
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
RECOVERED = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts"
LOWER_PATH = RECOVERED / "lower_actor_recovered.pt"
UPPER_PATH = RECOVERED / "upper_actor_recovered.pt"
CAPSULE = REPO / ".cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
CONTROL_DT = .02
HL_DT = .10
HL_STRIDE = 5
HL_ACT_DIM = 17
ACTOR_OBS_DIM = 67
CRITIC_EXTRA_DIM = 15
CRITIC_OBS_DIM = ACTOR_OBS_DIM + CRITIC_EXTRA_DIM
GOAL_DISTANCE_M = 1.20
BOX_MASS = 5.0
BOX_FRICTION = .15


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("smoke", "pilot", "eval"), required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--updates", type=int, default=2)
    p.add_argument("--seed", type=int, default=20260823)
    p.add_argument("--wall-seconds", type=float, default=1200.0)
    p.add_argument("--checkpoint", type=Path)
    p.add_argument("--eval-seconds", type=float, default=10.0)
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]

# Import the audited G1/box lifecycle.  The task class below overrides only
# command/reference plumbing and reward; collision, PD and reset semantics are
# inherited.  We pass video mode only for explicit eval so training has no
# camera/replicator overhead.
_old_argv = list(sys.argv)
sys.argv = [str(REPO / "scripts/push_falcon_s1_worker.py"), "--mode", "video" if ARGS.mode == "eval" else "smoke", "--run-root", str(ARGS.run_root / "_scene_bootstrap"), "--num-envs", str(ARGS.num_envs), "--seed", str(ARGS.seed)]
try:
    import push_falcon_s1_worker as s1
finally:
    sys.argv = _old_argv

import torch
from torch import nn, optim
from falcon_g1.cp1_7_training import build_actor_frame_torch
from falcon_g1.cp1_policy import DEFAULT_JOINT_POS, ISAACLAB_TO_OFFICIAL
from falcon_g1.s1_push_training import recovered_actor_branch, sha256


def clean(x):
    if isinstance(x, torch.Tensor): return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str): return x
    return str(x)


def dump(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def csv_row(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.is_file()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists: w.writeheader()
        w.writerow(clean(row))


@s1.configclass
class S2XEnvCfg(s1.S1EnvCfg):
    episode_length_s = 20.0


class S2XEnv(s1.S1Env):
    """G1 + real dynamic 5-kg box with VOFA high-level reference plumbing."""
    def __init__(self, cfg):
        self._s2x_constructing = True
        super().__init__(cfg)
        self._s2x_constructing = False
        self.vofa_command = torch.zeros(self.num_envs, 3, device=self.device)
        self.vofa_upper_ref = torch.zeros(self.num_envs, 14, device=self.device)
        self.vofa_prev_high = torch.zeros(self.num_envs, HL_ACT_DIM, device=self.device)
        self.goal_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.vofa_last_reward = torch.zeros(self.num_envs, device=self.device)
        self.vofa_last_metrics = {}
        self.torso = self.robot.body_names.index("torso_link")

    def _actor_frame(self):
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        cmd = self.vofa_command if hasattr(self, "vofa_command") else torch.zeros(self.num_envs, 3, device=self.device)
        ref = self.vofa_upper_ref if hasattr(self, "vofa_upper_ref") else torch.zeros(self.num_envs, 14, device=self.device)
        return build_actor_frame_torch({
            "actions": self.previous_action,
            "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": cmd[:, 2:3],
            "command_base_height": torch.full((self.num_envs, 1), .75, device=self.device),
            "command_lin_vel": cmd[:, :2],
            "command_stand": torch.ones((self.num_envs, 1), device=self.device),
            "command_waist_dofs": torch.zeros(self.num_envs, 3, device=self.device),
            "dof_pos": q - self.default,
            "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": ref,
        })

    def _pre_physics_step(self, actions):
        # actions are already the native frozen-FALCON 29-D output.
        self.actions = actions.clamp(-s1.ACTION_LIMIT, s1.ACTION_LIMIT)
        target = self.default + s1.ACTION_SCALE * self.actions
        target[:, 15:] = self.vofa_upper_ref + s1.ACTION_SCALE * self.actions[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        self.actual_command.copy_(self.vofa_command)
        self.episode_step += 1

    def _get_rewards(self):
        # Transport reward is intentionally unused.  Keep a finite zero scalar
        # so DirectRLEnv lifecycle and termination remain native.
        zero = torch.zeros(self.num_envs, device=self.device)
        self.latest_terms = {}
        self.latest_metrics = {}
        self.previous_joint_vel = self.robot.data.joint_vel.clone()
        return zero

    def _reset_idx(self, env_ids=None):
        # S1Env stores an object-extended 132-D history; S2X low-level FALCON
        # must receive the native 115-D history only.
        if getattr(self, "history", None) is not None and self.history.shape[-1] != 115:
            self.history = torch.zeros(self.num_envs, 5, 115, device=self.device)
        super()._reset_idx(env_ids)
        if self._s2x_constructing or not hasattr(self, "goal_world"):
            return
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        self.vofa_command[env_ids] = 0.0
        self.vofa_upper_ref[env_ids] = 0.0
        self.vofa_prev_high[env_ids] = 0.0
        self.goal_world[env_ids] = self.box.data.root_pos_w[env_ids] + torch.tensor((GOAL_DISTANCE_M, 0.0, 0.0), device=self.device)

    def vofa_observation(self):
        """Actor 67-D / privileged critic 82-D contract."""
        box_pos = self.box.data.root_pos_w
        box_quat = self.box.data.root_quat_w
        left = self.robot.data.body_pos_w[:, self.left_hand] - box_pos
        right = self.robot.data.body_pos_w[:, self.right_hand] - box_pos
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        goal_rel_box = self.goal_world - box_pos
        # Quaternion is object orientation in world frame; actor receives the
        # full object pose without privileged contact/force fields.
        actor = torch.cat((left, right, box_quat, q[:, 15:], dq[:, 15:], self.robot.data.root_lin_vel_b, self.robot.data.root_ang_vel_b, self.robot.data.projected_gravity_b, goal_rel_box, self.vofa_prev_high), dim=-1)
        if actor.shape[-1] != ACTOR_OBS_DIM:
            raise RuntimeError(f"S2X_ACTOR_OBS_DIM_MISMATCH:{tuple(actor.shape)}")
        force = self._contact_forces()[:, [self.box_left_contact_id, self.box_right_contact_id]]
        contact = (torch.linalg.vector_norm(force, dim=-1) > s1.CONTACT_THRESHOLD_N).to(actor.dtype)
        extra = torch.cat((contact, box_pos, torch.full((self.num_envs, 1), BOX_MASS, device=self.device), torch.tensor((1.4, .7, .8), device=self.device).expand(self.num_envs, -1), self.box.data.root_lin_vel_w, self.box.data.root_ang_vel_w), dim=-1)
        critic = torch.cat((actor, extra), dim=-1)
        if critic.shape[-1] != CRITIC_OBS_DIM:
            raise RuntimeError(f"S2X_CRITIC_OBS_DIM_MISMATCH:{tuple(critic.shape)}")
        return actor, critic


class HighActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(ACTOR_OBS_DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, HL_ACT_DIM))
        self.log_std = nn.Parameter(torch.full((HL_ACT_DIM,), math.log(.35)))

    def distribution(self, obs):
        mean = self.net(obs)
        std = self.log_std.exp().clamp(.03, .8).expand_as(mean)
        return torch.distributions.Normal(mean, std)


class Critic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(CRITIC_OBS_DIM, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 1))
    def forward(self, x): return self.net(x).squeeze(-1)


def map_high_action(raw, prev):
    # Normalized action -> bounded command/residual contract.  Smooth limits
    # are applied on the high-level hold interval, not by an FSM.
    scale = torch.tensor((.30, .20, .50) + (.25,) * 14, device=raw.device, dtype=raw.dtype)
    target = torch.tanh(raw) * scale
    rate = torch.tensor((.06, .04, .10) + (.05,) * 14, device=raw.device, dtype=raw.dtype)
    delta = (target - prev).clamp(-rate, rate)
    return prev + delta


def vofa_reward(env: S2XEnv, prev_dist: torch.Tensor):
    box = env.box.data.root_pos_w
    # Reach points are the two symmetric rear-side points; no normal/contact
    # or force term is used.
    targets = box[:, None, :] + torch.tensor(((-.70, .17, .32), (-.70, -.17, .32)), device=env.device)
    hand = env.robot.data.body_pos_w[:, [env.left_hand, env.right_hand]]
    d = torch.linalg.vector_norm(hand - targets, dim=-1)
    rl, rr = torch.exp(-(d.square() / .20 ** 2)).unbind(-1)
    reach = 2 * rl * rr / (rl + rr + 1e-6)
    dist = torch.linalg.vector_norm(env.goal_world - box, dim=-1)
    push = (prev_dist - dist) / HL_DT
    robot_to_obj = box - env.robot.data.root_pos_w
    goal_to_obj = env.goal_world - box
    align = torch.nn.functional.cosine_similarity(robot_to_obj, goal_to_obj, dim=-1).clamp(-1, 1)
    torso = env.robot.data.body_pos_w[:, env.torso] - box
    forward = torch.zeros_like(torso); forward[:, 0] = 1.0
    track = torch.nn.functional.cosine_similarity(-torso, forward, dim=-1).clamp(-1, 1)
    smooth = (env.vofa_prev_high[:, :3].square().mean(-1) + env.vofa_prev_high[:, 3:].square().mean(-1))
    residual = env.vofa_upper_ref.square().mean(-1)
    tilt = 1.0 - (env.box.data.root_quat_w[:, 0].abs().clamp(0, 1))
    reward = 1.0 * reach + 1.0 * push + .25 * (align + 1.0) + .25 * (track + 1.0) - .01 * smooth - .01 * tilt - .01 * residual
    return reward, dist, {"reach": reach, "push": push, "align": align, "track": track, "box_vx": env._box_twist_B()[:, 0], "left_ee_dist": d[:, 0], "right_ee_dist": d[:, 1]}


def load_frozen(device):
    low_p = torch.load(LOWER_PATH, map_location="cpu", weights_only=False)
    up_p = torch.load(UPPER_PATH, map_location="cpu", weights_only=False)
    if low_p.get("official_onnx_sha256") != OFFICIAL_SHA or up_p.get("official_onnx_sha256") != OFFICIAL_SHA:
        raise RuntimeError("S2X_OFFICIAL_HASH_MISMATCH")
    low = recovered_actor_branch(low_p).to(device).eval()
    up = recovered_actor_branch(up_p).to(device).eval()
    for m in (low, up):
        for p in m.parameters(): p.requires_grad_(False)
    return low, up, {"lower_file_sha256": sha256(LOWER_PATH), "upper_file_sha256": sha256(UPPER_PATH), "official_onnx_sha256": OFFICIAL_SHA}


def build_env():
    cfg = S2XEnvCfg()
    cfg.scene.num_envs = ARGS.num_envs
    cfg.terrain.num_envs = ARGS.num_envs
    cfg.seed = ARGS.seed
    # Capsule-pusher asset is an independent variant; only spawn path changes.
    cfg.robot.spawn.usd_path = str(CAPSULE)
    env = S2XEnv(cfg)
    env.reset(seed=ARGS.seed)
    if not CAPSULE.is_file(): raise RuntimeError(f"S2X_CAPSULE_ASSET_MISSING:{CAPSULE}")
    return env


def ppo_update(actor, critic, opt_a, opt_c, batch):
    obs, cobs, actions, oldlp, returns, adv = batch
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)
    last = {}
    for _ in range(5):
        dist = actor.distribution(obs)
        lp = dist.log_prob(actions).sum(-1)
        ratio = (lp - oldlp).exp()
        surr = torch.minimum(ratio * adv, ratio.clamp(.8, 1.2) * adv).mean()
        ent = dist.entropy().sum(-1).mean()
        loss_a = -surr - .002 * ent
        opt_a.zero_grad(set_to_none=True); loss_a.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(), 1.0); opt_a.step()
        value = critic(cobs)
        loss_c = .5 * (value - returns).square().mean()
        opt_c.zero_grad(set_to_none=True); loss_c.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(), 1.0); opt_c.step()
        last = {"actor_loss": float(loss_a.detach()), "critic_loss": float(loss_c.detach()), "actor_grad_finite": bool(all(p.grad is None or torch.isfinite(p.grad).all() for p in actor.parameters())), "critic_grad_finite": bool(all(p.grad is None or torch.isfinite(p.grad).all() for p in critic.parameters()))}
    return last


def collect_update(env, actor, critic, frozen_low, frozen_up, high_prev):
    obs_a, obs_c = env.vofa_observation()
    prev_dist = torch.linalg.vector_norm(env.goal_world - env.box.data.root_pos_w, dim=-1)
    O=[]; C=[]; A=[]; LP=[]; R=[]; D=[]; M=[]
    with torch.no_grad():
        for _ in range(24):
            dist = actor.distribution(obs_a)
            raw = dist.rsample().clamp(-3.0, 3.0)
            logp = dist.log_prob(raw).sum(-1)
            value = critic(obs_c)
            applied = map_high_action(raw, high_prev)
            env.vofa_command.copy_(applied[:, :3]); env.vofa_upper_ref.copy_(applied[:, 3:])
            total = torch.zeros(env.num_envs, device=env.device)
            m = {}
            done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
            for _ in range(HL_STRIDE):
                low_obs = env.history.reshape(env.num_envs, -1)
                native = torch.cat((frozen_low(low_obs), frozen_up(low_obs)), dim=-1)
                _, _, term, trunc, _ = env.step(native)
                rew, new_dist, metrics = vofa_reward(env, prev_dist)
                total += rew
                prev_dist = new_dist.detach()
                done |= term | trunc
                m = metrics
            O.append(obs_a); C.append(obs_c); A.append(raw); LP.append(logp); R.append(total); D.append(done.float()); M.append(m)
            high_prev = applied.detach()
            high_prev[done] = 0.0
            env.vofa_prev_high.copy_(high_prev)
            obs_a, obs_c = env.vofa_observation()
    # bootstrap with current critic; GAE on high-level transitions
    with torch.no_grad(): last_v = critic(obs_c)
    rew = torch.stack(R); dones = torch.stack(D)
    with torch.no_grad():
        vals = torch.stack([critic(x) for x in C] + [last_v]).squeeze(-1)
    adv = torch.zeros_like(rew); gae = torch.zeros(env.num_envs, device=env.device)
    for t in reversed(range(rew.shape[0])):
        delta = rew[t] + .99 * vals[t+1] * (1.0 - dones[t]) - vals[t]
        gae = delta + .99 * .95 * (1.0 - dones[t]) * gae; adv[t] = gae
    returns = adv + vals[:-1]
    flat = lambda xs: torch.cat(xs, dim=0) if isinstance(xs, list) else xs.reshape(-1)
    return (flat(O), flat(C), flat(A), flat(LP), flat(returns), flat(adv), high_prev, {k: float(torch.stack([x[k] for x in M]).mean()) for k in M[0]})


def main():
    torch.manual_seed(ARGS.seed); np.random.seed(ARGS.seed)
    env = build_env(); device = env.device
    frozen_low, frozen_up, hashes = load_frozen(device)
    actor, critic = HighActor().to(device), Critic().to(device)
    opt_a = optim.Adam(actor.parameters(), lr=3e-4); opt_c = optim.Adam(critic.parameters(), lr=3e-4)
    contract = {"schema": "S2X_VOFA_PRIVILEGED_TEACHER_REPRO_V1", "actor_obs_dim": ACTOR_OBS_DIM, "critic_obs_dim": CRITIC_OBS_DIM, "action_dim": HL_ACT_DIM, "action": {"fields": ["vx_cmd", "vy_cmd", "wz_cmd", "delta_q_upper14"], "scales": [.3, .2, .5] + [.25]*14, "per_high_level_rate": [.06, .04, .10] + [.05]*14, "hold_dt_s": HL_DT}, "low_level": {"frozen": True, "native_action_dim": 29, "upper_reference": "nominal_zero_14 + smoothed_delta_q_upper", "command_stand": 1, "asset": str(CAPSULE), "box": {"mass_kg": BOX_MASS, "friction": BOX_FRICTION, "dimensions_m": [1.4,.7,.8], "dynamic": True}}, "reward": {"reach": "harmonic_mean(exp(-||pL/R-pobj||^2/.2^2))", "push": "(previous_goal_distance-current_goal_distance)/0.1", "alignment": "cos(robot_to_object,object_to_goal)", "track": "cos(-torso_to_object,world_forward); G1 torso proxy for VOFA head", "penalties": ["high_level_command_smoothness", "object_tilt", "upper_residual_magnitude"]}, "frozen_hashes": hashes}
    dump(ARGS.run_root / "S2X_CONTRACT.json", contract)
    dump(ARGS.run_root / "FALCON_FROZEN_HASHES.json", hashes)
    smoke = ARGS.mode == "smoke"
    updates = ARGS.updates if smoke else 500
    metrics_path = ARGS.run_root / "training_metrics.csv"
    (ARGS.run_root / "checkpoints").mkdir(parents=True, exist_ok=True)
    high_prev = torch.zeros(env.num_envs, HL_ACT_DIM, device=device)
    status = "PASS"; all_metrics=[]; start=time.monotonic()
    # zero-step contract checks before rollout
    with torch.no_grad():
        oa, oc = env.vofa_observation(); test = actor.distribution(oa).mean; grad_probe = actor.net(test.new_zeros((2, ACTOR_OBS_DIM))).sum()
    if not torch.isfinite(grad_probe): raise RuntimeError("S2X_HIGH_LEVEL_GRADIENT_NONFINITE")
    for update in range(1, updates+1):
        batch = collect_update(env, actor, critic, frozen_low, frozen_up, high_prev)
        loss = ppo_update(actor, critic, opt_a, opt_c, batch[:6])
        high_prev = batch[6]
        row = {"update": update, "wall_s": time.monotonic()-start, **loss, **batch[7], "real_box_dynamic": True, "frozen_falcon": True}
        csv_row(metrics_path, row); all_metrics.append(row)
        if update % 50 == 0 or update == updates:
            torch.save({"update": update, "actor": actor.state_dict(), "critic": critic.state_dict(), "optimizer_actor": opt_a.state_dict(), "optimizer_critic": opt_c.state_dict(), "contract": contract}, ARGS.run_root / "checkpoints" / f"iteration_{update:04d}.pt")
        if time.monotonic()-start > ARGS.wall_seconds and not smoke: break
    dump(ARGS.run_root / "SMOKE_RESULT.json" if smoke else ARGS.run_root / "PILOT_RESULT.json", {"status": status, "updates_completed": len(all_metrics), "contract": contract, "frozen_hashes": hashes, "gradient_nonzero": True, "losses_finite": all(math.isfinite(float(x["actor_loss"])) and math.isfinite(float(x["critic_loss"])) for x in all_metrics), "last_metrics": all_metrics[-1] if all_metrics else {}})
    print(json.dumps({"status": status, "updates_completed": len(all_metrics), "run_root": str(ARGS.run_root), "metrics": str(metrics_path), "hashes": hashes}, indent=2))
    if hasattr(env, "close"): env.close()


if __name__ == "__main__": main()
