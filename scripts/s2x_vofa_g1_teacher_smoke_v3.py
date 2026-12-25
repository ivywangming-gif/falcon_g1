#!/usr/bin/env python3
"""VOFA-G1 privileged teacher interface lock and fresh PPO smoke.

The low level is deliberately *not* a learned S2X/S1 branch.  It is the
verified official G1 FALCON ONNX contract (50 Hz), driving the existing 200 Hz
Isaac Lab PD lifecycle.  Only the 17-D privileged high-level teacher is
trainable in this file.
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
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
SPHERE_USD = REPO / ".cache/s2x_v3_sphere/g1_usd/g1_29dof_sphere_pusher.usda"
SPHERE_CONTRACT = REPO.parent / "runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/SPHERE_ONLY_ASSET_CONTRACT.json"
OLD_REF = REPO.parent / "runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json"
OFFICIAL_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
VOFA_CONFIG_SHA = "0fe4b6f39802e66b9011ac0aa4c5f6686934713be69603cf0da86c38bcc4fcc7"
VOFA_MODEL_SHA = "982863b94f625657fdd4330e581171ed6261328a1ab83c2f402440e8cb4b3796"

PHYSICS_DT = 0.005
FALCON_HZ = 50
HL_HZ = 50
PD_HZ = 200
HL_DT = 0.02
ACTION_DIM = 17
ACTOR_OBS_DIM = 71
CRITIC_OBS_DIM = 85
GAMMA = 0.995
GAE_LAMBDA = 0.95
PPO_LR = 2e-5
PPO_EPOCHS = 10
PPO_MINIBATCHES = 4
PPO_CLIP = 0.2
INIT_LOGSTD = -2.9
HORIZON = 32
BOX_MASS = 5.0
BOX_FRICTION = 0.15
BOX_DIMS = (1.40, 0.70, 0.80)
GOAL_DISTANCE = 1.20


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--num-envs", type=int, default=64)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--seed", type=int, default=20260824)
    return p.parse_args()


ARGS = parse_args()
ARGS.run_root = ARGS.run_root.resolve()
ARGS.run_root.mkdir(parents=True, exist_ok=True)
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]

# push_falcon_s1_worker parses its own command line at import time and owns the
# already verified DirectRLEnv/PD/contact lifecycle.  It sees smoke mode here,
# so no cameras or Replicator are created.
_argv = list(sys.argv)
_scene_mode = os.environ.get("S2X_SCENE_MODE", "smoke")
sys.argv = [str(REPO / "scripts/push_falcon_s1_worker.py"), "--mode", _scene_mode, "--run-root", str(ARGS.run_root / "_scene_bootstrap"), "--num-envs", str(ARGS.num_envs), "--seed", str(ARGS.seed)]
try:
    import push_falcon_s1_worker as s1
finally:
    sys.argv = _argv

import torch
from torch import nn, optim
import torch.nn.functional as F
import onnxruntime as ort

from falcon_g1.cp1_7_training import build_actor_frame_torch


def sha256(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def clean(x):
    if isinstance(x, torch.Tensor):
        return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (int, bool, np.integer)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write_json(path: Path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def append_csv(path: Path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if not exists:
            w.writeheader()
        w.writerow(clean(row))


def quat_rotate(q, v):
    w, x, y, z = q.unbind(-1)
    qv = torch.stack((x, y, z), -1)
    uv = torch.cross(qv, v, dim=-1)
    uuv = torch.cross(qv, uv, dim=-1)
    return v + 2.0 * (w.unsqueeze(-1) * uv + uuv)


def quat_rotate_inverse(q, v):
    return quat_rotate(torch.cat((q[..., :1], -q[..., 1:]), -1), v)


def quat_to_base_columns(root_q, obj_q):
    basis = torch.eye(3, device=root_q.device, dtype=root_q.dtype).expand(root_q.shape[0], -1, -1)
    world_cols = quat_rotate(obj_q.unsqueeze(1).expand(-1, 3, -1), basis)
    base_cols = quat_rotate_inverse(root_q.unsqueeze(1).expand(-1, 3, -1), world_cols)
    return base_cols[..., :2].reshape(root_q.shape[0], 6)


@s1.configclass
class TeacherEnvCfg(s1.S1EnvCfg):
    episode_length_s = 20.0


class TeacherEnv(s1.S1Env):
    """S1 lifecycle with only official-ONNX command/reference plumbing."""

    def __init__(self, cfg):
        super().__init__(cfg)
        self.vofa_command = torch.zeros(self.num_envs, 3, device=self.device)
        self.upper_ref = torch.tensor(json.loads(OLD_REF.read_text())["upper_q_14d"], device=self.device, dtype=torch.float32).expand(self.num_envs, -1).clone()
        self.high_action = torch.zeros(self.num_envs, ACTION_DIM, device=self.device)
        self.goal_world = torch.zeros(self.num_envs, 3, device=self.device)
        self.sphere_offsets = torch.tensor(((0.098, -0.01462729, 0.010), (0.098, 0.01462729, 0.010)), device=self.device)

    def _actor_frame(self):
        q = self.robot.data.joint_pos[:, self.to_official]
        dq = self.robot.data.joint_vel[:, self.to_official]
        cmd = self.vofa_command if hasattr(self, "vofa_command") else torch.zeros(self.num_envs, 3, device=self.device)
        ref = self.upper_ref if hasattr(self, "upper_ref") else torch.zeros(self.num_envs, 14, device=self.device)
        return build_actor_frame_torch({
            "actions": self.previous_action,
            "base_ang_vel": self.robot.data.root_ang_vel_b,
            "command_ang_vel": cmd[:, 2:3],
            "command_base_height": torch.full((self.num_envs, 1), 0.75, device=self.device),
            "command_lin_vel": cmd[:, :2],
            # VOFA's walking-mode indicator is a task contract, not a
            # nonzero-velocity predicate.  Keep the historical predicate by
            # default for old callers, while allowing the locked G1 VOFA
            # adapter to request the official fixed walking=1 semantics.
            "command_stand": (torch.ones((self.num_envs, 1), device=self.device)
                               if os.environ.get("S2X_FIXED_WALKING_FLAG", "0") == "1"
                               else (cmd.abs().sum(-1, keepdim=True) > 1e-6).float()),
            "command_waist_dofs": torch.zeros(self.num_envs, 3, device=self.device),
            "dof_pos": q - self.default,
            "dof_vel": dq,
            "projected_gravity": self.robot.data.projected_gravity_b,
            "ref_upper_dof_pos": ref,
        })

    def _pre_physics_step(self, native_action):
        # native_action is the frozen ONNX 29-D output in official order.
        action_limit = 100.0 if os.environ.get("S2X_OFFICIAL_ACTION_CLIP", "0") == "1" else s1.ACTION_LIMIT
        self.actions = native_action.clamp(-action_limit, action_limit)
        target = self.default + s1.ACTION_SCALE * self.actions
        target[:, 15:] = self.upper_ref + s1.ACTION_SCALE * self.actions[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        self.actual_command.copy_(self.vofa_command)
        self.episode_step += 1

    def _get_rewards(self):
        # The DirectRLEnv lifecycle still needs a finite scalar.  PPO uses the
        # VOFA terms computed in this file, never this transport value.
        self.latest_terms = {}
        self.latest_metrics = {}
        self.previous_joint_vel = self.robot.data.joint_vel.clone()
        return torch.zeros(self.num_envs, device=self.device)

    def _reset_idx(self, env_ids=None):
        # S1's historical object task appends 17 fields (132-D).  Official
        # FALCON ONNX consumes exactly five native 115-D frames.
        if getattr(self, "history", None) is not None and self.history.shape[-1] != 115:
            self.history = torch.zeros(self.num_envs, 5, 115, device=self.device)
        super()._reset_idx(env_ids)
        if not hasattr(self, "upper_ref"):
            return
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        env_ids = env_ids.to(device=self.device, dtype=torch.long)
        # Keep S1 lower reset, replace only the official upper reference and
        # initialize the native history at the same state (no stale jump).
        q_off = self.robot.data.joint_pos[env_ids][:, self.to_official].clone()
        q_off[:, 15:] = self.upper_ref[env_ids]
        q_isaac = q_off[:, self.to_isaac]
        self.robot.write_joint_state_to_sim(q_isaac, torch.zeros_like(q_isaac), None, env_ids)
        self.vofa_command[env_ids] = 0.0
        self.high_action[env_ids] = 0.0
        self.goal_world[env_ids] = self.box.data.root_pos_w[env_ids] + torch.tensor((GOAL_DISTANCE, 0.0, 0.0), device=self.device)
        self.robot.write_data_to_sim()
        self.box.write_data_to_sim()
        frame = self._actor_frame()
        self.history[env_ids] = frame[env_ids].unsqueeze(1).expand(-1, 5, -1)
        self.previous_action[env_ids] = self.actions[env_ids]

    def sphere_centers(self):
        p = self.robot.data.body_pos_w[:, [self.left_hand, self.right_hand]]
        q = self.robot.data.body_quat_w[:, [self.left_hand, self.right_hand]]
        off = self.sphere_offsets.unsqueeze(0).expand(self.num_envs, -1, -1)
        return p + quat_rotate(q, off)

    def actor_critic_obs(self):
        root_p = self.robot.data.root_pos_w
        root_q = self.robot.data.root_quat_w
        box_p = self.box.data.root_pos_w
        box_q = self.box.data.root_quat_w
        sphere = self.sphere_centers()
        # All geometric fields seen by the actor are robot-base frame.
        ee_obj = quat_rotate_inverse(root_q.unsqueeze(1).expand(-1, 2, -1), sphere - box_p.unsqueeze(1)).reshape(self.num_envs, 6)
        obj_rot6 = quat_to_base_columns(root_q, box_q)
        goal_xy = quat_rotate_inverse(root_q, self.goal_world - box_p)[:, :2]
        obj_base_rel = quat_rotate_inverse(root_q, box_p - root_p)
        actor = torch.cat((ee_obj, obj_rot6, goal_xy, self.robot.data.root_lin_vel_b, self.robot.data.root_ang_vel_b, self.robot.data.projected_gravity_b, self.robot.data.joint_pos[:, self.to_official][..., 15:], self.robot.data.joint_vel[:, self.to_official][..., 15:], self.high_action, obj_base_rel), -1)
        if actor.shape[-1] != ACTOR_OBS_DIM:
            raise RuntimeError(f"VOFA_ACTOR_OBS_DIM:{tuple(actor.shape)}")
        # Privileged critic extension (14): legal left/right contact, object
        # body twist (6), mass (1), dimensions (3), object CoM base xy (2).
        matrix = self._contact_forces()
        f = matrix[:, [self.box_left_contact_id, self.box_right_contact_id]]
        c = (torch.linalg.vector_norm(f, dim=-1) > s1.CONTACT_THRESHOLD_N).float()
        box_lin_b = quat_rotate_inverse(box_q, self.box.data.root_lin_vel_w)
        box_ang_b = quat_rotate_inverse(box_q, self.box.data.root_ang_vel_w)
        dim = torch.tensor(BOX_DIMS, device=self.device).expand(self.num_envs, -1)
        extra = torch.cat((c, box_lin_b, box_ang_b, torch.full((self.num_envs, 1), BOX_MASS, device=self.device), dim, obj_base_rel[:, :2]), -1)
        critic = torch.cat((actor, extra), -1)
        if critic.shape[-1] != CRITIC_OBS_DIM:
            raise RuntimeError(f"VOFA_CRITIC_OBS_DIM:{tuple(critic.shape)}")
        return actor, critic


class OfficialOnnx:
    def __init__(self, path: Path):
        if sha256(path) != OFFICIAL_ONNX_SHA:
            raise RuntimeError("OFFICIAL_G1_FALCON_ONNX_SHA_MISMATCH")
        self.session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        shape = self.session.get_inputs()[0].shape
        if list(shape) != [1, 575]:
            raise RuntimeError(f"OFFICIAL_ONNX_SHAPE:{shape}")

    def __call__(self, history):
        x = history.detach().cpu().numpy().astype(np.float32)
        out = np.stack([self.session.run(None, {self.input_name: row[None, :]})[0][0] for row in x], 0)
        return torch.from_numpy(out).to(history.device, dtype=torch.float32)


class HighActor(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(71, 256), nn.Tanh(), nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 128), nn.Tanh(), nn.Linear(128, 17))
        self.log_std = nn.Parameter(torch.full((17,), INIT_LOGSTD))

    def dist(self, obs):
        mean = self.net(obs)
        return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))


class HighCritic(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(85, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(), nn.Linear(256, 128), nn.Tanh(), nn.Linear(128, 1))

    def forward(self, obs):
        return self.net(obs).squeeze(-1)


def map_high_action(raw, prev):
    scale = torch.tensor((.30, .20, .50) + (.25,) * 14, device=raw.device)
    max_rate = torch.tensor((.012, .008, .020) + (.010,) * 14, device=raw.device)
    target = torch.tanh(raw) * scale
    return prev + (target - prev).clamp(-max_rate, max_rate)


def vofa_reward(env: TeacherEnv, previous):
    sphere = env.sphere_centers()
    box = env.box.data.root_pos_w
    d = torch.linalg.vector_norm(sphere - box.unsqueeze(1), dim=-1)
    r_l = torch.exp(-d[:, 0].square() / (2.0 ** 2))
    r_r = torch.exp(-d[:, 1].square() / (2.0 ** 2))
    reach = 2.0 * r_l * r_r / (r_l + r_r + 1e-8)
    goal_d = torch.linalg.vector_norm(env.goal_world - box, dim=-1)
    push = torch.exp(-goal_d.square() / (10.0 ** 2))
    robot_obj = box - env.robot.data.root_pos_w
    obj_goal = env.goal_world - box
    cos = F.cosine_similarity(robot_obj, obj_goal, dim=-1).clamp(-1.0, 1.0)
    align = torch.exp(-(torch.acos(cos).square() / (.25 ** 2)))
    # Only the requested VOFA terms plus small generic policy penalties.  The
    # head/camera term is intentionally absent, not replaced by a torso proxy.
    smooth = (env.high_action - previous).square().mean(-1)
    upper_residual = (env.upper_ref - env.upper_ref.new_tensor(json.loads(OLD_REF.read_text())["upper_q_14d"])).square().mean(-1)
    tilt = 1.0 - env.box.data.root_quat_w[:, 0].abs().clamp(0.0, 1.0)
    terms = {"reach_raw": reach, "reach_weighted": 1.25 * reach, "push_raw": push, "push_weighted": 2.5 * push, "alignment_raw": align, "alignment_weighted": 2.0 * align, "smooth_penalty": -0.01 * smooth, "upper_residual_penalty": -0.01 * upper_residual, "object_tilt_penalty": -0.01 * tilt, "left_ee_distance": d[:, 0], "right_ee_distance": d[:, 1], "goal_distance": goal_d, "root_vx": env.robot.data.root_lin_vel_b[:, 0], "box_vx": env.box.data.root_lin_vel_w[:, 0]}
    reward = terms["reach_weighted"] + terms["push_weighted"] + terms["alignment_weighted"] + terms["smooth_penalty"] + terms["upper_residual_penalty"] + terms["object_tilt_penalty"]
    return reward, terms


def ppo_update(actor, critic, oa, oc, actions, old_lp, returns, adv, opt_a, opt_c):
    n = oa.shape[0]
    idx = torch.arange(n, device=oa.device)
    last = {}
    for _ in range(PPO_EPOCHS):
        idx = idx[torch.randperm(n, device=oa.device)]
        for mb in torch.chunk(idx, PPO_MINIBATCHES):
            dist = actor.dist(oa[mb])
            lp = dist.log_prob(actions[mb]).sum(-1)
            ratio = (lp - old_lp[mb]).exp()
            clipped = ratio.clamp(1.0 - PPO_CLIP, 1.0 + PPO_CLIP) * adv[mb]
            loss_a = -torch.minimum(ratio * adv[mb], clipped).mean()
            loss_c = .5 * (critic(oc[mb]) - returns[mb]).square().mean()
            opt_a.zero_grad(set_to_none=True); loss_a.backward(); opt_a.step()
            opt_c.zero_grad(set_to_none=True); loss_c.backward(); opt_c.step()
            last = {"actor_loss": float(loss_a.detach()), "critic_loss": float(loss_c.detach()), "actor_grad_norm": float(torch.sqrt(sum((p.grad.square().sum() for p in actor.parameters() if p.grad is not None)))), "critic_grad_norm": float(torch.sqrt(sum((p.grad.square().sum() for p in critic.parameters() if p.grad is not None))))}
    return last


def build_env():
    cfg = TeacherEnvCfg()
    cfg.scene.num_envs = ARGS.num_envs
    cfg.terrain.num_envs = ARGS.num_envs
    cfg.robot.spawn.usd_path = str(SPHERE_USD)
    cfg.seed = ARGS.seed
    env = TeacherEnv(cfg)
    env.reset(seed=ARGS.seed)
    return env


def main():
    if sha256(ONNX) != OFFICIAL_ONNX_SHA:
        raise RuntimeError("OFFICIAL_ONNX_SHA_MISMATCH")
    if not SPHERE_USD.is_file():
        raise RuntimeError(f"SPHERE_ASSET_MISSING:{SPHERE_USD}")
    torch.manual_seed(ARGS.seed); np.random.seed(ARGS.seed)
    env = build_env()
    onnx = OfficialOnnx(ONNX)
    actor, critic = HighActor().to(env.device), HighCritic().to(env.device)
    opt_a = optim.Adam(actor.parameters(), lr=PPO_LR)
    opt_c = optim.Adam(critic.parameters(), lr=PPO_LR)
    nominal = json.loads(OLD_REF.read_text())["upper_q_14d"]
    contract = {"interface": "S2X_VOFA_G1_TEACHER_INTERFACE_LOCK_V1", "low_level": {"type": "official_g1_falcon_onnx", "sha256": OFFICIAL_ONNX_SHA, "hz": FALCON_HZ, "physics_pd_hz": PD_HZ, "history_frames": 5, "action_scale": .25, "base_height_m": .75, "sphere_asset": str(SPHERE_USD), "sphere_contract": str(SPHERE_CONTRACT), "nominal_upper_reference": str(OLD_REF)}, "high_level": {"actor_mlp": [71, 256, 128, 128, 17], "critic_mlp": [85, 256, 256, 128, 1], "action_fields": ["vx_cmd", "vy_cmd", "wz_cmd", "delta_q_upper14"], "action_scales": [.30, .20, .50] + [.25] * 14, "per_20ms_slew": [.012, .008, .020] + [.010] * 14, "hz": HL_HZ}, "ppo": {"lr_actor": PPO_LR, "lr_critic": PPO_LR, "gamma": GAMMA, "gae_lambda": GAE_LAMBDA, "entropy_coef": 0.0, "initial_logstd": INIT_LOGSTD, "horizon": HORIZON, "epochs": PPO_EPOCHS, "minibatches": PPO_MINIBATCHES, "clip": PPO_CLIP}, "task": {"box_mass_kg": BOX_MASS, "box_friction": BOX_FRICTION, "box_dimensions_m": BOX_DIMS, "fixed_goal_distance_m": GOAL_DISTANCE, "head_tracking": "REMOVED_AS_VISION_COUPLED_TERM", "randomization": "fixed primitive intentional simplification"}, "vofa_source": {"teacher_config_sha256": VOFA_CONFIG_SHA, "teacher_model_sha256": VOFA_MODEL_SHA, "model_role": "HIGH_LEVEL_PRIVILEGED_TEACHER", "low_level_reference_in_config": "models/falcon_model_10000.pt"}, "reward": {"reach": "harmonic_mean(exp(-d_L^2/2^2), exp(-d_R^2/2^2))", "reach_weight": 1.25, "push": "exp(-||p_goal-p_obj||^2/10^2)", "push_weight": 2.5, "alignment": "exp(-(acos(cos(robot-object, object-goal))^2/.25^2))", "alignment_weight": 2.0, "head": "REMOVED_AS_VISION_COUPLED_TERM", "penalties": ["high-level smoothness", "upper residual", "object tilt"]}}
    write_json(ARGS.run_root / "VOFA_G1_TEACHER_INTERFACE_LOCK.json", contract)
    write_json(ARGS.run_root / "FROZEN_LOW_LEVEL_CONTRACT.json", {"onnx_sha256": OFFICIAL_ONNX_SHA, "onnx_input_shape": [1, 575], "onnx_output_shape": [1, 29], "sphere_sha256": sha256(SPHERE_USD), "reference": nominal})
    metrics = ARGS.run_root / "training_metrics.csv"
    prev_high = torch.zeros(ARGS.num_envs, ACTION_DIM, device=env.device)
    all_rows = []
    start = time.monotonic()
    for update in range(1, ARGS.updates + 1):
        obs_a, obs_c = env.actor_critic_obs()
        prev_goal = torch.linalg.vector_norm(env.goal_world - env.box.data.root_pos_w, dim=-1)
        store = {k: [] for k in ("oa", "oc", "a", "lp", "r", "done", "v")}
        sums = {}
        with torch.no_grad():
            for _ in range(HORIZON):
                dist = actor.dist(obs_a)
                raw = dist.sample().clamp(-4.0, 4.0)
                lp = dist.log_prob(raw).sum(-1)
                val = critic(obs_c)
                applied = map_high_action(raw, prev_high)
                env.vofa_command.copy_(applied[:, :3]); env.upper_ref.copy_(env.upper_ref.new_tensor(nominal).expand(ARGS.num_envs, -1) + applied[:, 3:])
                native = onnx(env.history.reshape(ARGS.num_envs, -1))
                _, _, term, trunc, _ = env.step(native)
                rew, terms = vofa_reward(env, prev_high)
                done = term | trunc
                store["oa"].append(obs_a); store["oc"].append(obs_c); store["a"].append(raw); store["lp"].append(lp); store["r"].append(rew); store["done"].append(done.float()); store["v"].append(val)
                for k, v in terms.items():
                    if v.ndim == 1: sums.setdefault(k, []).append(float(v.mean()))
                prev_high = applied.detach(); prev_high[done] = 0.0; env.high_action.copy_(prev_high)
                obs_a, obs_c = env.actor_critic_obs()
        with torch.no_grad(): bootstrap = critic(obs_c)
        rewards = torch.stack(store["r"]); dones = torch.stack(store["done"]); values = torch.stack(store["v"] + [bootstrap])
        adv = torch.zeros_like(rewards); gae = torch.zeros(ARGS.num_envs, device=env.device)
        for t in reversed(range(HORIZON)):
            delta = rewards[t] + GAMMA * values[t + 1] * (1.0 - dones[t]) - values[t]
            gae = delta + GAMMA * GAE_LAMBDA * (1.0 - dones[t]) * gae; adv[t] = gae
        returns = adv + values[:-1]
        flat = lambda xs: torch.cat(xs, 0)
        adv_flat = (adv.reshape(-1) - adv.mean()) / (adv.std() + 1e-8)
        loss = ppo_update(actor, critic, flat(store["oa"]), flat(store["oc"]), flat(store["a"]), flat(store["lp"]), returns.reshape(-1), adv_flat, opt_a, opt_c)
        row = {"update": update, "elapsed_s": time.monotonic() - start, "reach_raw": float(np.mean(sums.get("reach_raw", [0]))), "reach_weighted": float(np.mean(sums.get("reach_weighted", [0]))), "push_raw": float(np.mean(sums.get("push_raw", [0]))), "alignment_raw": float(np.mean(sums.get("alignment_raw", [0]))), "left_ee_distance": float(np.mean(sums.get("left_ee_distance", [0]))), "right_ee_distance": float(np.mean(sums.get("right_ee_distance", [0]))), "root_vx": float(np.mean(sums.get("root_vx", [0]))), "box_vx": float(np.mean(sums.get("box_vx", [0]))), "approach_cmd_vx": float(env.vofa_command[:, 0].mean()), "fall_or_termination_rate": float(dones.mean()), "illegal_contact_rate": float((env._contact_forces()[:, env.illegal_ids].norm(dim=-1) > s1.CONTACT_THRESHOLD_N).float().mean()), **loss}
        append_csv(metrics, row); all_rows.append(row)
        torch.save({"update": update, "actor": actor.state_dict(), "critic": critic.state_dict(), "optimizer_actor": opt_a.state_dict(), "optimizer_critic": opt_c.state_dict(), "contract": contract}, ARGS.run_root / f"checkpoint_update_{update:04d}.pt")
        print(json.dumps(row), flush=True)
    result = {"status": "PASS", "updates": ARGS.updates, "fresh_initialization": True, "reach_first5": float(np.mean([x["reach_raw"] for x in all_rows[:5]])), "reach_last5": float(np.mean([x["reach_raw"] for x in all_rows[-5:]])), "ee_distance_first5": float(np.mean([x["left_ee_distance"] + x["right_ee_distance"] for x in all_rows[:5]])), "ee_distance_last5": float(np.mean([x["left_ee_distance"] + x["right_ee_distance"] for x in all_rows[-5:]])), "gait_stable": bool(max(x["fall_or_termination_rate"] for x in all_rows) < .05), "metrics": str(metrics), "checkpoint": str(ARGS.run_root / f"checkpoint_update_{ARGS.updates:04d}.pt")}
    write_json(ARGS.run_root / "SMOKE_RESULT.json", result)
    print(json.dumps(result, indent=2), flush=True)
    env.close()
    s1.simulation_app.close()


if __name__ == "__main__":
    main()
