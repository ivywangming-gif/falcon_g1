#!/usr/bin/env python3
"""S2X VOFA-G1 V11 pre-push progress campaign.

This is an isolated wrapper around the audited V9/V10 lifecycle.  It keeps
the official G1 FALCON ONNX, sphere asset, observation/history contract and
PPO horizon untouched.  V11's only task-specific changes are the explicit
forward-only high-level vx map and a potential-based, pre-contact progress
term derived from the archived Oracle first-contact geometry.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
V10_PATH = REPO / "scripts/s2x_vofa_g1_v10_overnight.py"
RUN_DEFAULT = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v11_prepush_progress_campaign_20260825")
ORACLE_METRICS = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v8_front_goal_reproduction_20260824_retry1/learning_root_cause_gate_20260824/oracle_forward/metrics.csv")
CONTROL_DT = 0.02
PHYSICS_DT = 0.005
EPISODE_SECONDS = 30.0
ORACLE_D_CONTACT = 1.0273992624769213
D_PRE = ORACLE_D_CONTACT + 0.15
SIGMA_D = 0.75
SIGMA_YAW = 0.6
GAMMA = 0.995
ACTION_DIM = 11
PROX_IDX = (0, 1, 2, 3, 7, 8, 9, 10)


def load_v10():
    spec = importlib.util.spec_from_file_location("s2x_v10_base_for_v11", V10_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("V11_V10_IMPORT_FAILED")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def clean(v: Any):
    try:
        import torch
        if isinstance(v, torch.Tensor):
            return clean(v.detach().cpu().tolist())
    except Exception:
        pass
    if isinstance(v, np.ndarray):
        return clean(v.tolist())
    if isinstance(v, dict):
        return {str(k): clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return float(v) if math.isfinite(float(v)) else None
    if isinstance(v, (int, bool, np.integer)) or v is None or isinstance(v, str):
        return v
    return str(v)


def write_json(path: Path, payload: Any):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")


def candidate_spec(name: str):
    name = name.lower()
    if name not in {"v11a", "v11b"}:
        raise ValueError(name)
    return {
        "candidate": name.upper(),
        "base": "S2X_VOFA_G1_OVERNIGHT_HIGH_LEVEL_CAMPAIGN",
        "fresh_initialization": True,
        "old_checkpoint_restore": False,
        "forward_only_vx": "a<=0 -> 0; a>0 -> 0.30+0.40*clip(a,0,1)",
        "prepush": {
            "enabled": True,
            "D_contact_m": ORACLE_D_CONTACT,
            "D_pre_m": D_PRE,
            "sigma_d_m": SIGMA_D,
            "sigma_yaw_rad": SIGMA_YAW,
            "weight": 0.5,
            "potential_based": True,
            "gate": "no_box_contact",
            "anneal_after_contact": True,
        },
        "face_patch": {"enabled": name == "v11b", "weight": 0.25 if name == "v11b" else 0.0,
                       "gate": "no_contact AND d_pre<0.60m", "sigma_m": 0.30},
        "frozen_contract": {
            "low_level": "official G1 FALCON ONNX",
            "sphere": "mainline sphere",
            "physics_hz": 200,
            "high_level_hz": 50,
            "history": 5,
            "walking_flag": 1,
            "root_height_m": 0.75,
            "waist": 0.0,
            "episode_length_s": EPISODE_SECONDS,
            "ppo_horizon": 32,
            "ppo_gamma": GAMMA,
            "ppo_gae_lambda": 0.95,
        },
        "oracle_source": str(ORACLE_METRICS),
    }


def install_v11_adapter(env, v10, candidate: str, weight_pre=0.5, weight_face=0.0):
    """Install only V11's outer command/reward layer on a V9-installed env."""
    import torch

    # V9 already sets this before constructing max_episode_length; repeat and
    # assert it so an accidental backend timeout cannot silently be shorter.
    env.cfg.episode_length_s = EPISODE_SECONDS
    env.v11_episode_length_s = EPISODE_SECONDS
    env.v11_expected_max_steps = int(round(EPISODE_SECONDS / CONTROL_DT))
    env.v11_weight_pre = float(weight_pre)
    env.v11_weight_face = float(weight_face)
    env.v11_prev_phi = torch.zeros(env.num_envs, device=env.device)
    env.v11_prev_face = torch.zeros(env.num_envs, device=env.device)
    env.v11_prev_no_contact = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    env.v11_contact_seen = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    env.v11_d_pre = float(D_PRE)

    original_reset = env._reset_idx

    def reset_v11(self, env_ids=None):
        original_reset(env_ids)
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        # Initialize potential from the post-reset state, avoiding a reset
        # spike.  The next reward is then a true finite difference.
        phi, face, _, _ = v11_potentials(self)
        self.v11_prev_phi[ids] = phi[ids]
        self.v11_prev_face[ids] = face[ids]
        self.v11_prev_no_contact[ids] = True
        self.v11_contact_seen[ids] = False

    def pre_v11(self, actions):
        if actions.shape[-1] != ACTION_DIM:
            raise RuntimeError(f"V11_ACTION_SHAPE:{tuple(actions.shape)}")
        raw = actions.float()
        bounded = raw.clamp(-1.0, 1.0)
        self.v11_raw_action = raw.clone()
        self.v9_previous_raw = self.raw_high_action.clone()
        self.raw_high_action = raw.clone()
        self.previous_physical_high_action = self.physical_high_action.clone()
        self.v9_previous_physical = self.physical_high_action.clone()
        # Explicit forward-only task adaptation.  Yaw remains bidirectional.
        vx = torch.where(bounded[:, 0] <= 0.0,
                         torch.zeros_like(bounded[:, 0]),
                         0.30 + 0.40 * bounded[:, 0].clamp(0.0, 1.0))
        wz = (1.6 * bounded[:, 2]).clamp(-1.0, 1.0)
        self.command = torch.stack((vx, torch.zeros_like(vx), wz), dim=-1)
        delta = 0.25 * bounded[:, 3:11]
        qref = self.old_upper.clone()
        idx = torch.as_tensor(PROX_IDX, device=self.device, dtype=torch.long)
        qref[:, idx] += delta
        qref = torch.maximum(torch.minimum(qref, self.q_upper[15:]), self.q_lower[15:])
        self.q_ref_upper = qref
        self.physical_high_action = torch.cat((self.command, delta), dim=-1)
        self.clip_fraction = (raw.abs() > 1.0).float().mean(-1)
        frame = self._native_frame()
        self.native_history = torch.roll(self.native_history, shifts=-1, dims=1)
        self.native_history[:, -1] = frame
        self.native_action = self.low_policy(self.native_history.reshape(self.num_envs, -1))
        target = self.default.unsqueeze(0).expand(self.num_envs, -1).clone()
        target[:, :15] = self.default[:15] + 0.25 * self.native_action[:, :15]
        target[:, 15:] = self.q_ref_upper + 0.25 * self.native_action[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        self.v11_target = target

    def reward_v11(self):
        base_get = self._v11_base_reward
        base = base_get()
        phi, face, dpre, yawerr = v11_potentials(self)
        met = self.latest_metrics
        left = met["left_contact"]
        right = met["right_contact"]
        contact = left | right
        bilateral = left & right
        no_contact = ~contact
        prev_no = self.v11_prev_no_contact
        # Only pre-contact transitions contribute; contact causes a smooth
        # finite-difference term to retire immediately.
        pre_gate = no_contact & prev_no
        pre_delta = self.v11_weight_pre * (GAMMA * phi - self.v11_prev_phi)
        face_delta = self.v11_weight_face * (GAMMA * face - self.v11_prev_face)
        pre_delta = torch.where(pre_gate, pre_delta, torch.zeros_like(pre_delta))
        face_delta = torch.where(pre_gate & (dpre < 0.60), face_delta, torch.zeros_like(face_delta))
        self.v11_prev_phi = phi.detach()
        self.v11_prev_face = face.detach()
        self.v11_prev_no_contact = no_contact.detach()
        self.v11_contact_seen |= contact.detach()
        self.latest_terms["pre_push_phi"] = phi
        self.latest_terms["pre_push_d_m"] = dpre
        self.latest_terms["pre_push_yaw_err_rad"] = yawerr
        self.latest_terms["pre_push_reward_raw"] = pre_delta
        self.latest_terms["pre_push_reward_weighted"] = pre_delta
        self.latest_terms["face_phi"] = face
        self.latest_terms["face_reward_weighted"] = face_delta
        self.latest_terms["pre_push_potential_delta"] = pre_delta + face_delta
        self.latest_metrics["pre_push_distance"] = dpre
        self.latest_metrics["pre_push_phi"] = phi
        self.latest_metrics["pre_push_yaw_error"] = yawerr
        self.latest_metrics["pre_push_face_phi"] = face
        self.latest_metrics["forward_physical_vx"] = self.command[:, 0]
        self.latest_metrics["forward_command_fraction"] = (self.command[:, 0] > 0).float()
        return base + CONTROL_DT * (pre_delta + face_delta)

    env._v11_base_reward = env._get_rewards
    env._reset_idx = types.MethodType(reset_v11, env)
    env._pre_physics_step = types.MethodType(pre_v11, env)
    env._get_rewards = types.MethodType(reward_v11, env)
    env.reset(seed=getattr(env, "v9_seed", None))
    return env


def v11_potentials(env):
    import torch
    root = env.robot.data.root_pos_w[:, :2]
    box = env.box.data.root_pos_w[:, :2]
    goal = env.v9_goal[:, :2]
    gvec = goal - box
    gnorm = torch.linalg.vector_norm(gvec, dim=-1).clamp_min(1e-8)
    g = gvec / gnorm.unsqueeze(-1)
    ppre = box - float(D_PRE) * g
    d = torch.linalg.vector_norm(root - ppre, dim=-1)
    q = env.robot.data.root_quat_w
    w, x, y, z = q.unbind(-1)
    fwd = torch.stack((1 - 2 * (y*y + z*z), 2 * (x*y + z*w)), dim=-1)
    fwd = fwd / torch.linalg.vector_norm(fwd, dim=-1, keepdim=True).clamp_min(1e-8)
    dot = (fwd * g).sum(-1).clamp(-1.0, 1.0)
    yaw = torch.acos(dot)
    phi = torch.exp(-(d / SIGMA_D).square()) * torch.exp(-(yaw / SIGMA_YAW).square())
    # A broad face patch is represented by the nearest point on a rectangle
    # on the goal-facing box face.  This is only enabled for V11B.
    lateral = torch.abs((root - box)[:, 1] - 0.0)
    face_dist = torch.linalg.vector_norm(torch.stack((torch.relu(d - 0.15), lateral), dim=-1), dim=-1)
    face = torch.exp(-(face_dist / 0.30).square())
    return phi, face, d, yaw


def patch_eval_images(v9):
    """Add a debug pre-push marker to V9's existing front/side/topdown images."""
    import cv2
    original = v9._eval_images

    def wrapped(env, v6, label, goal_xy, robot_xy, box_xy, traj_robot, traj_box):
        images = original(env, v6, label, goal_xy, robot_xy, box_xy, traj_robot, traj_box)
        top = images[2].copy()
        xmin, xmax, ymin, ymax = -3.8, 4.2, -3.8, 3.8
        g = np.asarray(goal_xy, dtype=float) - np.asarray(box_xy, dtype=float)
        gn = np.linalg.norm(g) or 1.0
        pp = np.asarray(box_xy, dtype=float) - D_PRE * g / gn
        def px(p):
            return (int((float(p[0])-xmin)/(xmax-xmin)*620+10), int((ymax-float(p[1]))/(ymax-ymin)*460+10))
        cv2.circle(top, px(pp), 7, (255, 0, 180), 2)
        cv2.putText(top, "pre-push", (px(pp)[0]+8, px(pp)[1]), cv2.FONT_HERSHEY_SIMPLEX, .45, (255,0,180), 1)
        return (images[0], images[1], top)
    v9._eval_images = wrapped


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=("config", "train", "eval"), default="config")
    p.add_argument("--candidate", choices=("v11a", "v11b"), default="v11a")
    p.add_argument("--run-root", type=Path, default=RUN_DEFAULT)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--updates", type=int, default=20)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-seconds", type=float, default=30.0)
    p.add_argument("--checkpoint-dir", type=Path, default=None)
    p.add_argument("--eval-updates", type=str, default="0,10,20")
    return p.parse_args()


def install_eval_no_auto_done(env, v6):
    """Keep terminal state visible to the deterministic evaluator.

    Isaac DirectRLEnv resets done environments inside ``step``.  For eval only,
    suppress the internal done signal and return the audited death predicate
    after the physics state has been written, so event frames and metrics are
    from the actual terminal state rather than a reset state.
    """
    import torch
    def no_internal_done(self):
        z = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        return z, z
    env._get_dones = types.MethodType(no_internal_done, env)
    raw_step = env.step
    def eval_step(self, action):
        obs, reward, _term, _trunc, info = raw_step(action)
        gravity = self.robot.data.projected_gravity_b
        matrix = self._box_contact_matrix()
        if self.illegal_ids.numel():
            illegal = torch.linalg.vector_norm(matrix[:, self.illegal_ids], dim=-1).amax(-1)
        else:
            illegal = torch.zeros(self.num_envs, device=self.device)
        died = ((self.robot.data.root_pos_w[:, 2] < .55)
                | (gravity[:, 2] > -.75)
                | (illegal > v6.ILLEGAL_TERMINATION_FORCE_N))
        trunc = torch.zeros_like(died)
        return obs, reward, died, trunc, info
    env.step = types.MethodType(eval_step, env)


def build_env(args, mode, root, v10):
    v9 = v10.load_v9_module()
    # Evaluation must use one environment: camera/video and per-episode metrics are
    # defined for a single deterministic rollout. Training keeps the requested count.
    nenv = 1 if mode == "eval" else args.num_envs
    v9_args = types.SimpleNamespace(num_envs=nenv, seed=args.seed)
    v6 = v9.import_v6_for_sim(v9_args, root, mode)
    env = v9.install_v9_env(v6.build_env(nenv, mode), v6, v9_args, v9)
    env.cfg.episode_length_s = EPISODE_SECONDS
    # The evaluator itself stops at exactly 30 s.  Give the eval-only Isaac
    # lifecycle a small timeout guard so DirectRLEnv cannot auto-reset on the
    # final sampled frame and contaminate the terminal video/metrics row.
    if mode == "eval":
        env.cfg.episode_length_s = EPISODE_SECONDS + 0.50
    # Retain the already-locked V10A fixed-head/body-forward adaptation while
    # adding V11's pre-push term. Its approach term is disabled (weight=0),
    # so V11 changes only the explicitly registered potential shaping.
    v10.install_candidate_reward(env, v10, "v10a", 0.30)
    install_v11_adapter(env, v10, args.candidate, 0.5, 0.25 if args.candidate.lower()=="v11b" else 0.0)
    # install_v11_adapter intentionally restores the frozen 30 s training
    # contract.  Re-apply the eval-only guard *after* that call; otherwise
    # DirectRLEnv auto-resets on the last 30 s sample.
    if mode == "eval":
        env.cfg.episode_length_s = EPISODE_SECONDS + 0.50
        install_eval_no_auto_done(env, v6)
    if int(round(float(env.max_episode_length))) < int(round(EPISODE_SECONDS / CONTROL_DT)):
        raise RuntimeError(f"V11_EPISODE_TIMEOUT_TOO_SHORT:{env.max_episode_length}")
    return v9, v6, env


def train(args):
    import torch
    from torch import optim
    v10 = load_v10()
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    v9, v6, env = build_env(args, "train", root, v10)
    actor = v9.V9Actor().to(env.device)
    critic = v9.V9Critic().to(env.device)
    cfg = v9.V9PPOConfig()
    oa = optim.Adam(actor.parameters(), lr=cfg.actor_lr)
    oc = optim.Adam(critic.parameters(), lr=cfg.critic_lr)
    obs, _ = env.reset(seed=args.seed)
    contract = v10.candidate_spec("v10a")
    contract.update(candidate_spec(args.candidate))
    contract.update({"run_root": str(root), "num_envs": args.num_envs, "updates": args.updates,
                     "episode_length_s": EPISODE_SECONDS, "effective_max_episode_steps": int(env.max_episode_length),
                     "command_resampling": "NONE; every high-level action held for one 20ms FALCON tick",
                     "oracle_first_contact": {"D_contact_m": ORACLE_D_CONTACT, "D_pre_m": D_PRE},
                     "no_old_checkpoint_loaded": True})
    write_json(root / "V11_CANDIDATE_CONTRACT.json", contract)
    torch.save({"update":0,"actor":actor.state_dict(),"critic":critic.state_dict(),"contract":contract}, root/"checkpoint_update_0000.pt")
    metrics = root / "training_metrics.csv"

    def gae(rewards, dones, values, next_value):
        adv = torch.zeros_like(rewards); carry = torch.zeros_like(next_value)
        for t in reversed(range(rewards.shape[0])):
            mask = 1.0 - dones[t]
            nxt = next_value if t == rewards.shape[0]-1 else values[t+1]
            carry = rewards[t] + cfg.gamma*nxt*mask - values[t] + cfg.gamma*cfg.gae_lambda*mask*carry
            adv[t] = carry
        return adv, adv + values

    for update in range(1, args.updates+1):
        st = {k:[] for k in ("oa","oc","a","lp","v","r","d")}; sums={}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                dist=actor.distribution(obs["policy"]); action=dist.sample(); lp=dist.log_prob(action).sum(-1)
                value=critic(obs["critic"]); nxt,reward,term,trunc,_=env.step(action); done=(term|trunc).float()
                for k,x in (("oa",obs["policy"]),("oc",obs["critic"]),("a",action),("lp",lp),("v",value),("r",reward),("d",done)): st[k].append(x.detach().clone())
                for k,x in env.latest_terms.items():
                    if isinstance(x,torch.Tensor) and x.ndim==1: sums.setdefault(k,[]).append(float(x.mean()))
                obs=nxt
        with torch.no_grad(): nv=critic(obs["critic"])
        stack={k:torch.stack(x) for k,x in st.items()}; adv,ret=gae(stack["r"],stack["d"],stack["v"],nv)
        adv=(adv-adv.mean())/(adv.std()+1e-8); flat={k:x.reshape((-1,)+x.shape[2:]) for k,x in stack.items()}; af=adv.reshape(-1); rf=ret.reshape(-1); n=af.numel(); last={}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n,device=env.device).chunk(cfg.mini_batches):
                dist=actor.distribution(flat["oa"][idx]); ratio=(dist.log_prob(flat["a"][idx]).sum(-1)-flat["lp"][idx]).exp()
                surr=torch.minimum(ratio*af[idx],ratio.clamp(1-cfg.clip_param,1+cfg.clip_param)*af[idx]); bound=torch.relu(actor(flat["oa"][idx]).abs()-1).square().mean(); al=-surr.mean()+cfg.bound_coef*bound; cl=.5*(critic(flat["oc"][idx])-rf[idx]).square().mean()
                oa.zero_grad(set_to_none=True); al.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(),1.0); oa.step(); oc.zero_grad(set_to_none=True); cl.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(),1.0); oc.step()
                last={"actor_loss":float(al.detach()),"critic_loss":float(cl.detach()),"bound_loss":float(bound.detach()),"actor_grad_finite":all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()),"critic_grad_finite":all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters())}
        row={"update":update,"mean_reward":float(stack["r"].mean()),"reach_raw":float(np.mean(sums.get("reach_raw",[0]))),"push_raw":float(np.mean(sums.get("push_raw",[0]))),"alignment_raw":float(np.mean(sums.get("alignment_raw",[0]))),"pre_push_phi":float(np.mean(sums.get("pre_push_phi",[0]))),"pre_push_distance":float(np.mean(sums.get("pre_push_d_m",[0]))),"pre_push_yaw_error":float(np.mean(sums.get("pre_push_yaw_err_rad",[0]))),"pre_push_reward":float(np.mean(sums.get("pre_push_reward_weighted",[0]))),"face_reward":float(np.mean(sums.get("face_reward_weighted",[0]))),"ee_distance":float((env.latest_metrics["left_distance"].mean()+env.latest_metrics["right_distance"].mean())/2),"root_vx":float(env.latest_metrics["root_vx"].mean()),"box_vx":float(env.latest_metrics["box_vx"].mean()),"goal_distance":float(env.latest_metrics["goal_distance"].mean()),"bilateral_fraction":float(env.latest_metrics["bilateral_contact"].float().mean()),"illegal_rate":float((env.latest_metrics["illegal_force"]>v6.ILLEGAL_TERMINATION_FORCE_N).float().mean()),"physical_vx_mean":float(env.command[:,0].mean()),"physical_vx_positive_fraction":float((env.command[:,0]>0).float().mean()),"raw_vx_mean":float(stack["a"][...,0].mean()),"raw_vx_std":float(stack["a"][...,0].std()),**last}
        with metrics.open("a",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row));
            if f.tell()==0:w.writeheader()
            w.writerow(clean(row))
        if update % 10 == 0 or update == args.updates:
            torch.save({"update":update,"actor":actor.state_dict(),"critic":critic.state_dict(),"optimizer_actor":oa.state_dict(),"optimizer_critic":oc.state_dict(),"contract":contract},root/f"checkpoint_update_{update:04d}.pt")
        print(json.dumps(clean(row)),flush=True)
    write_json(root/"V11_TRAIN_RESULT.json",{"status":"PASS","candidate":args.candidate.upper(),"updates":args.updates,"fresh_initialization":True,"episode_length_s":EPISODE_SECONDS,"metrics":str(metrics)})
    env.close(); v6.simulation_app.close()


def eval_checkpoints(args):
    import torch
    v10=load_v10(); root=args.run_root.resolve(); v9,v6,env=build_env(args,"eval",root,v10); patch_eval_images(v9)
    actor=v9.V9Actor().to(env.device); actor.eval(); d=args.checkpoint_dir.resolve(); nums=[int(x.strip()) for x in args.eval_updates.split(',') if x.strip()]
    items=[(f"u{n}",d/f"checkpoint_update_{n:04d}.pt") for n in nums]
    for _,p in items:
        if not p.is_file(): raise FileNotFoundError(p)
    cases={"FRONT":((1.8,0.0),(3.0,0.0)),"LEFT45":((1.8,0.0),(3*math.cos(math.pi/4),3*math.sin(math.pi/4))),"RIGHT45":((1.8,0.0),(3*math.cos(-math.pi/4),3*math.sin(-math.pi/4))),"LEFT90":((1.8,0.0),(0.0,3.0)),"RIGHT90":((1.8,0.0),(0.0,-3.0))}
    all_summary={}
    try:
        for label,p in items:
            payload=torch.load(p,map_location=env.device,weights_only=False); actor.load_state_dict(payload["actor"],strict=True); actor.eval(); ck={}
            for i,(case,(obj,goal)) in enumerate(cases.items()):
                out=root/"evaluation"/label/case
                ck[case]=v9._eval_case(env,v6,actor,f"{label}_{case}",obj,goal,out,args.seed+i,float(args.eval_seconds),True)
            all_summary[label]=ck; write_json(root/f"{label}_EVALUATION_SUMMARY.json",{"candidate":args.candidate.upper(),"checkpoint":str(p),"deterministic_mean":True,"eval_seconds":args.eval_seconds,"cases":ck})
        write_json(root/"V11_EVALUATION_SUMMARY.json",{"candidate":args.candidate.upper(),"deterministic_mean":True,"eval_seconds":args.eval_seconds,"checkpoints":{k:str(p) for k,p in items},"cases":all_summary})
    finally:
        env.close(); v6.simulation_app.close()
    return all_summary


def main():
    args=parse_args(); root=args.run_root.resolve(); root.mkdir(parents=True,exist_ok=True)
    if args.mode=="config":
        payload={"campaign":"S2X_VOFA_G1_V11_PREPUSH_PROGRESS_CAMPAIGN","episode_length_s":EPISODE_SECONDS,"eval_max_seconds":30.0,"ppo_horizon":32,"candidates":{k:candidate_spec(k) for k in ("v11a","v11b")},"oracle_source":str(ORACLE_METRICS),"D_contact_m":ORACLE_D_CONTACT,"D_pre_m":D_PRE,"command_resampling":"NONE"}
        write_json(root/"V11_PREPUSH_CONFIGS.json",payload); (root/"V11_PREPUSH_CONFIGS.md").write_text("# V11 pre-push campaign\n\n"+json.dumps(clean(payload),indent=2)+"\n"); print(json.dumps(clean(payload),indent=2)); return 0
    if args.mode=="train": train(args); return 0
    if args.mode=="eval": eval_checkpoints(args); return 0
    return 0


if __name__=="__main__": raise SystemExit(main())
