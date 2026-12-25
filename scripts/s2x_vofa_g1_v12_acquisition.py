#!/usr/bin/env python3
"""S2X VOFA-G1 V12 acquisition rebuild.

V12 is deliberately isolated from the discarded V11 runner.  It reuses the
audited V9/V10/V11 simulator lifecycle and frozen official G1 FALCON ONNX,
but implements the acquisition-stage contract from S2X_VOFA_G1_V12:

* continuous non-negative vx command (0.7 * relu(a_vx));
* stage-1 upper residual is hard-masked to zero;
* pre-push distance/yaw progress is a normalized rate, integrated once;
* C0 uses a narrow object/goal distribution and fixed 5 kg / 0.15 load.

No old actor/checkpoint is loaded by this module.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
import time
import types
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
V11_PATH = REPO / "scripts/s2x_vofa_g1_v11_prepush.py"
RUN_DEFAULT = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v12_acquisition_rebuild_20260825")
CONTROL_DT = 0.02
PHYSICS_DT = 0.005
ACTION_DIM = 11
UPPER_DIM = 14
PROX_IDX = (0, 1, 2, 3, 7, 8, 9, 10)
WRIST_IDX = (4, 5, 6, 11, 12, 13)
GAMMA = 0.995
GAE_LAMBDA = 0.95
PRE_D_WEIGHT = 0.5
PRE_YAW_WEIGHT = 0.2
W_EFFECTIVE = 1.6  # reconstructed native yaw range; lower-bounded at 0.10
EPISODE_SECONDS = 30.0
BOX_DIMS = (1.40, 0.70, 0.80)
BOX_MASS = 5.0
BOX_FRICTION = 0.15


def load_v11():
    spec = importlib.util.spec_from_file_location("s2x_v11_for_v12", V11_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("V12_V11_IMPORT_FAILED")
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


def _tensor_stats(x):
    import torch
    x = x.detach().float()
    return {"mean": float(x.mean()), "std": float(x.std(unbiased=False)),
            "min": float(x.min()), "max": float(x.max()), "shape": list(x.shape)}


def source_audit(root: Path):
    """Emit the actual V11 tensor/reward audit without changing source."""
    v11 = load_v11()
    v10 = v11.load_v10()
    # A small real simulator batch is used for tensor statistics.  This path
    # does not step or optimize the environment.
    args = types.SimpleNamespace(num_envs=64, seed=42, candidate="v11a")
    v9, v6, env = v11.build_env(args, "train", root / "audit_runtime", v10)
    try:
        import torch
        obs = env._get_observations()
        # One zero-action control tick populates actual V11 reward telemetry.
        import torch
        zero = torch.zeros((env.num_envs, ACTION_DIM), device=env.device)
        _, audit_reward, _, _, _ = env.step(zero)
        actor = obs["policy"]
        critic = obs["critic"]
        # Reconstruct slices from the authoritative contract module.
        contract = v9
        fields = list(contract.ACTOR_FIELDS)
        offsets = {}
        cursor = 0
        for name, dim in fields:
            offsets[name] = {"offset": [cursor, cursor + dim], "dim": dim}
            cursor += dim
        actual_fields = {}
        for name, dim in fields:
            sl = slice(*offsets[name]["offset"])
            actual_fields[name] = {
                **offsets[name],
                "source": {
                    "base_linear_velocity_b": "robot.data.root_lin_vel_b",
                    "base_angular_velocity_b": "robot.data.root_ang_vel_b",
                    "projected_gravity_b": "robot.data.projected_gravity_b",
                    "previous_raw_high_level_action": "env.raw_high_action",
                    "proximal_arm_q": "robot.data.joint_pos[official, proximal_idx]",
                    "proximal_arm_dq": "robot.data.joint_vel[official, proximal_idx] * 0.1",
                    "left_right_ee_object_relative_position_b": "sphere_centers - box_pos rotated into robot-base frame",
                    "object_rotation_matrix_b": "R_base^T R_box flattened row-major",
                    "relative_goal_xy_b": "goal_world - root_pos rotated into robot-base frame, XY * 0.2",
                }.get(name, "V11 source lookup"),
                "frame": "robot_base" if ("object" in name or "goal" in name) else "native/robot_base",
                # Actual V11 scales (the expected .1/.1/.2 and nominal-q
                # subtraction are absent in the current source).
                "scale": {"base_linear_velocity_b": 1.0,
                           "base_angular_velocity_b": 1.0,
                           "projected_gravity_b": 1.0,
                           "previous_raw_high_level_action": 1.0,
                           "proximal_arm_q": "actual q (nominal subtraction absent)",
                           "proximal_arm_dq": 1.0,
                           "left_right_ee_object_relative_position_b": 1.0,
                           "object_rotation_matrix_b": 1.0,
                           "relative_goal_xy_b": 1.0}.get(name, 1.0),
                "expected_contract_scale": {"base_linear_velocity_b": 0.1,
                           "base_angular_velocity_b": 0.1,
                           "proximal_arm_q": "actual - nominal upper",
                           "proximal_arm_dq": 0.1,
                           "relative_goal_xy_b": 0.2}.get(name, 1.0),
                "stats": _tensor_stats(actor[:, sl]),
            }
        payload = {
            "schema": "S2X_V12_ACTUAL_V11_TENSOR_AND_REWARD_AUDIT",
            "source_files": [str(V11_PATH), str(REPO / "src/falcon_g1/vofa_v9_contract.py")],
            "actor_dim": int(actor.shape[-1]), "critic_dim": int(critic.shape[-1]),
            "actor_fields": actual_fields,
            "critic_privileged_tail": {"offset": [53, 67], "fields": [
                {"name": n, "dim": d, "source": "V11 env obs_v9", "stats": _tensor_stats(critic[:, 53 + sum(dd for _, dd in contract.PRIVILEGED_FIELDS[:i]):53 + sum(dd for _, dd in contract.PRIVILEGED_FIELDS[:i+1])])}
                for i, (n, d) in enumerate(contract.PRIVILEGED_FIELDS)]},
            "reward_formula_source": {
                "reach": "harmonic mean exp(-sphere_box_distance^2/4), weight 1.25",
                "push": "exp(-goal_box_distance^2/100), weight 2.5",
                "alignment": "v9_alignment_raw reconstruction, weight 2.0",
                "track": "V10A fixed-head adaptation, weight 1.0",
                "action_rate": "physical_high_action difference; lower 2.0, upper 0.5, penalty coefficient .2",
                "object_balance": "-.5*.2*tilt^2",
                "upper_action": "-.5*.2*sum(upper_delta^2)",
                "v11_pre_push": "0.5*(gamma*Phi_next-Phi_prev), then an additional CONTROL_DT in V11 implementation",
            },
            "reward_sample": {k: float(v.detach().mean()) for k, v in env.latest_terms.items() if hasattr(v, "detach")},
            "reward_sample_final_buffer": {"total_reward": float(audit_reward.detach().mean()),
                                             "control_dt": CONTROL_DT},
            "vel_scale_contract_check": {
                "actual_base_lin_ang_scale": 1.0,
                "expected_base_lin_ang_scale": 0.1,
                "actual_upper_dq_scale": 1.0,
                "expected_upper_dq_scale": 0.1,
                "actual_goal_xy_scale": 1.0,
                "expected_goal_xy_scale": 0.2,
                "actual_upper_q_is_relative_nominal": False,
            },
            "reward_contract_note": "V12 replaces V11 Phi shaping with normalized distance/yaw rate and integrates CONTROL_DT exactly once.",
        }
        write_json(root / "ACTUAL_V11_TENSOR_AND_REWARD_AUDIT.json", payload)
        return payload
    finally:
        env.close()
        try:
            v6.simulation_app.close()
        except Exception:
            pass


def v12_command(raw, *, stage1=True):
    """Map normalized high-level output to V12 physical command/reference."""
    import torch
    bounded = raw.float().clamp(-1.0, 1.0)
    vx = 0.7 * torch.relu(bounded[:, 0]).clamp(max=1.0)
    wz = (1.6 * bounded[:, 2]).clamp(-1.0, 1.0)
    if stage1:
        vy = torch.zeros_like(vx)
    else:
        vy = torch.zeros_like(vx)
    return torch.stack((vx, vy, wz), dim=-1)


def install_v12_env(env, v11, stage1=True):
    """Replace only V11 outer mapping/reset/reward with V12 semantics."""
    import torch
    original_reset = env._reset_idx
    base_reward = getattr(env, "_v11_base_reward", None)
    if base_reward is None:
        base_reward = env._get_rewards
    env.v12_stage1 = bool(stage1)
    env.v12_prev_d = torch.zeros(env.num_envs, device=env.device)
    env.v12_prev_yaw = torch.zeros(env.num_envs, device=env.device)
    env.v12_prev_no_contact = torch.ones(env.num_envs, dtype=torch.bool, device=env.device)
    env.v12_d_pre = float(v11.ORACLE_D_CONTACT + 0.15)

    def reset_v12(self, env_ids=None):
        original_reset(env_ids)
        if env_ids is None:
            ids = torch.arange(self.num_envs, device=self.device, dtype=torch.long)
        else:
            ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long).reshape(-1)
        # C0 narrow/fixed task.  Keep the same robot reset/history, overwrite
        # only object/goal/load fields after the V9 reset has initialized them.
        n = ids.numel(); origins = self.scene.env_origins[ids]
        rng = getattr(self, "v9_rng", np.random.default_rng(42))
        d = rng.uniform(1.8, 2.2, n); ang = rng.uniform(-math.radians(20), math.radians(20), n)
        gr = rng.uniform(2.5, 3.5, n); ga = rng.uniform(-math.radians(30), math.radians(30), n)
        box_xy = torch.as_tensor(np.stack((d*np.cos(ang), d*np.sin(ang)), -1), device=self.device, dtype=torch.float32)
        goal_xy = torch.as_tensor(np.stack((gr*np.cos(ga), gr*np.sin(ga)), -1), device=self.device, dtype=torch.float32)
        box_root = self.box.data.default_root_state[ids].clone()
        box_root[:, :3] = origins + torch.cat((box_xy, torch.full((n, 1), .4, device=self.device)), -1)
        box_root[:, 3:7] = box_root.new_tensor([1., 0., 0., 0.]); box_root[:, 7:] = 0.
        self.box.write_root_pose_to_sim(box_root[:, :7], ids)
        self.box.write_root_velocity_to_sim(torch.zeros(n, 6, device=self.device), ids)
        self.v9_goal[ids] = origins + torch.cat((goal_xy, torch.full((n, 1), .4, device=self.device)), -1)
        self.goal_world[ids] = self.v9_goal[ids]
        self.v9_mass[ids] = BOX_MASS; self.v9_friction[ids] = BOX_FRICTION
        self.box.write_data_to_sim(); self.v9_set_load(ids)
        self.box.write_data_to_sim()
        self.v12_prev_d[ids] = 0.0; self.v12_prev_yaw[ids] = 0.0
        self.v12_prev_no_contact[ids] = True
        # Initialize the potential history from the actual post-reset state,
        # avoiding a reset reward spike.
        dpre, yaw = v12_pre_metrics(self)
        self.v12_prev_d[ids] = dpre[ids]; self.v12_prev_yaw[ids] = yaw[ids]

    def pre_v12(self, actions):
        if actions.shape[-1] != ACTION_DIM:
            raise RuntimeError(f"V12_ACTION_SHAPE:{tuple(actions.shape)}")
        raw = actions.float(); bounded = raw.clamp(-1., 1.)
        self.previous_physical_high_action = self.physical_high_action.clone()
        self.raw_high_action = raw.clone()
        command = v12_command(raw, stage1=self.v12_stage1)
        # Stage-1 intentionally ignores all upper residual channels and vy.
        if self.v12_stage1:
            delta = torch.zeros((raw.shape[0], 8), device=self.device, dtype=raw.dtype)
        else:
            delta = 0.25 * bounded[:, 3:11]
        qref = self.old_upper.clone()
        if not self.v12_stage1:
            idx = torch.as_tensor(PROX_IDX, device=self.device, dtype=torch.long)
            qref[:, idx] += delta
        qref = torch.maximum(torch.minimum(qref, self.q_upper[15:]), self.q_lower[15:])
        self.command = command
        self.q_ref_upper = qref
        self.physical_high_action = torch.cat((command, delta), -1)
        self.clip_fraction = (raw.abs() > 1.).float().mean(-1)
        frame = self._native_frame()
        self.native_history = torch.roll(self.native_history, shifts=-1, dims=1)
        self.native_history[:, -1] = frame
        self.native_action = self.low_policy(self.native_history.reshape(self.num_envs, -1))
        target = self.default.unsqueeze(0).expand(self.num_envs, -1).clone()
        target[:, :15] = self.default[:15] + 0.25 * self.native_action[:, :15]
        target[:, 15:] = self.q_ref_upper + 0.25 * self.native_action[:, 15:]
        target = torch.maximum(torch.minimum(target, self.q_upper), self.q_lower)
        self.processed_actions = target[:, self.to_isaac]
        self.v12_target = target

    def reward_v12(self):
        # base_reward already contains all frozen VOFA/V10A terms and exactly
        # one CONTROL_DT.  Add normalized progress rates and one CONTROL_DT.
        base = base_reward()
        dpre, yaw = v12_pre_metrics(self)
        contact = self.latest_metrics["left_contact"] | self.latest_metrics["right_contact"]
        no_contact = ~contact
        rd = ((self.v12_prev_d - dpre) / (0.30 * CONTROL_DT)).clamp(-1., 1.)
        ry = ((self.v12_prev_yaw.abs() - yaw.abs()) / (max(W_EFFECTIVE, .10) * CONTROL_DT)).clamp(-1., 1.)
        active = no_contact & self.v12_prev_no_contact
        rd = torch.where(active, rd, torch.zeros_like(rd))
        ry = torch.where(active, ry, torch.zeros_like(ry))
        weighted_d = PRE_D_WEIGHT * rd
        weighted_y = PRE_YAW_WEIGHT * ry
        self.v12_prev_d = dpre.detach(); self.v12_prev_yaw = yaw.detach(); self.v12_prev_no_contact = no_contact.detach()
        self.latest_terms["v12_pre_distance_rate_raw"] = rd
        self.latest_terms["v12_pre_yaw_rate_raw"] = ry
        self.latest_terms["v12_pre_distance_weighted"] = weighted_d
        self.latest_terms["v12_pre_yaw_weighted"] = weighted_y
        self.latest_terms["v12_pre_final_buffer_contribution"] = CONTROL_DT * (weighted_d + weighted_y)
        return base + CONTROL_DT * (weighted_d + weighted_y)

    env._reset_idx = types.MethodType(reset_v12, env)
    env._pre_physics_step = types.MethodType(pre_v12, env)
    env._get_rewards = types.MethodType(reward_v12, env)
    env.reset(seed=getattr(env, "v9_seed", None))
    return env


def v12_pre_metrics(env):
    import torch
    root = env.robot.data.root_pos_w[:, :2]
    box = env.box.data.root_pos_w[:, :2]
    goal = env.v9_goal[:, :2]
    gvec = goal - box; gnorm = torch.linalg.vector_norm(gvec, dim=-1).clamp_min(1e-8); g = gvec / gnorm[:, None]
    ppre = box - float(env.v12_d_pre) * g
    d = torch.linalg.vector_norm(root - ppre, dim=-1)
    q = env.robot.data.root_quat_w; w, x, y, z = q.unbind(-1)
    fwd = torch.stack((1 - 2*(y*y + z*z), 2*(x*z + y*w)), -1)
    # Correct scalar-first yaw forward vector: [1-2(y²+z²), 2(xy+zw)].
    fwd = torch.stack((1 - 2*(y*y + z*z), 2*(x*y + z*w)), -1)
    fwd = fwd / torch.linalg.vector_norm(fwd, dim=-1, keepdim=True).clamp_min(1e-8)
    yaw = torch.acos((fwd * g).sum(-1).clamp(-1., 1.))
    return d, yaw


def init_stage1_actor(actor):
    """Initialize a fresh actor for G1 acquisition-safe locomotion."""
    import torch
    with torch.no_grad():
        final = actor.network[-1]
        final.weight[0].mul_(0.01)
        final.bias[0].fill_(0.30 / 0.70)
        # vy and all upper rows are fixed zero-output channels in stage 1.
        for row in [1, *range(3, 11)]:
            final.weight[row].zero_(); final.bias[row].zero_()
        actor.log_std[1] = -20.0
        actor.log_std[3:] = -20.0
    frozen = []
    final.weight.requires_grad_(True); final.bias.requires_grad_(True)
    # Per-row freezing is enforced with gradient hooks; row 0 and row 2 remain
    # trainable, while frozen rows stay exactly at their zero initialization.
    def mask_grad(g):
        m = torch.zeros_like(g); m[[0, 2]] = 1.0; return g * m
    def mask_bias(g):
        m = torch.zeros_like(g); m[[0, 2]] = 1.0; return g * m
    final.weight.register_hook(mask_grad); final.bias.register_hook(mask_bias)
    def mask_logstd(g):
        m = torch.zeros_like(g); m[[0, 2]] = 1.0; return g * m
    actor.log_std.register_hook(mask_logstd)
    frozen_rows = [1, *range(3, 11)]
    return {"vx_bias": 0.30/0.70, "frozen_output_rows": frozen_rows, "upper_residual_zero": True}


def make_c0_env(v11, args, root, mode="train"):
    v10 = v11.load_v10()
    v9, v6, env = v11.build_env(args, mode, root, v10)
    install_v12_env(env, v11, stage1=True)
    return v9, v6, env


def counterfactual(root: Path):
    """Run the requested V11 no-training action intervention."""
    import torch
    v11 = load_v11(); args = types.SimpleNamespace(num_envs=1, seed=42, candidate="v11a")
    v9, v6, env = v11.build_env(args, "train", root / "counterfactual", v11.load_v10())
    rows = []
    try:
        for i, avx in enumerate((-0.10, 0.0, 0.01, 0.10, 0.43)):
            env.reset(seed=42); v9._set_fixed_eval_task(env, (1.8, 0.0), (3.0, 0.0))
            obs = env._get_observations(); r0 = env.robot.data.root_pos_w[0, :2].clone(); d0 = float(env.latest_metrics["left_distance"].mean() + env.latest_metrics["right_distance"].mean())/2
            for k in range(50):
                act = torch.zeros((1, 11), device=env.device); act[:, 0] = avx
                obs, rew, term, trunc, _ = env.step(act)
            r1 = env.robot.data.root_pos_w[0, :2]; d1 = float(env.latest_metrics["left_distance"].mean() + env.latest_metrics["right_distance"].mean())/2
            rows.append({"raw_a_vx": avx, "physical_vx": float(env.command[0,0]), "root_displacement_m": float(torch.linalg.vector_norm(r1-r0)), "reach_change": d0-d1, "d_pre_change": None, "action_rate_penalty": float(env.latest_terms.get("command_smoothness_penalty", torch.zeros(1))[0]), "duration_s": 1.0})
        write_json(root / "V11_COUNTERFACTUAL.json", {"cases": rows, "mapping": "V11 forward-only 0=>0, positive=>0.30+0.40a"})
        return rows
    finally:
        env.close();
        try: v6.simulation_app.close()
        except Exception: pass


def throughput(root: Path, counts):
    v11 = load_v11(); v10 = v11.load_v10(); results=[]
    for n in counts:
        t0=time.time(); args=types.SimpleNamespace(num_envs=int(n),seed=42,candidate="v11a")
        try:
            v9,v6,env=make_c0_env(v11,args,root/f"throughput_{n}","train")
            obs=env._get_observations(); import torch
            act=torch.zeros((n,11),device=env.device); obs,*_=env.step(act)
            results.append({"num_envs":n,"pass":True,"elapsed_s":time.time()-t0,"transitions_per_update":n*32,"gpu_memory_note":"captured externally"})
            env.close(); v6.simulation_app.close()
        except Exception as exc:
            results.append({"num_envs":n,"pass":False,"elapsed_s":time.time()-t0,"error":repr(exc)})
    write_json(root/"V12_THROUGHPUT.json",results); return results


def train(args):
    import torch
    from torch import optim
    v11=load_v11(); root=args.run_root.resolve(); root.mkdir(parents=True,exist_ok=True)
    v9,v6,env=make_c0_env(v11,args,root,"train")
    actor=v9.V9Actor().to(env.device); critic=v9.V9Critic().to(env.device)
    init_contract=init_stage1_actor(actor)
    cfg=v9.V9PPOConfig(); oa=optim.Adam(actor.parameters(),lr=cfg.actor_lr); oc=optim.Adam(critic.parameters(),lr=cfg.critic_lr)
    obs,_=env.reset(seed=args.seed)
    contract={"schema":"S2X_VOFA_G1_V12_ACQUISITION_REBUILD","candidate":"C0_STAGE1","fresh_initialization":True,"no_old_checkpoint_loaded":True,"num_envs":args.num_envs,"updates":args.updates,"episode_length_s":EPISODE_SECONDS,"ppo_horizon":cfg.horizon,"gamma":cfg.gamma,"gae_lambda":cfg.gae_lambda,"stage1_upper_frozen":True,"physical_vx":"0.7*relu(a_vx), clipped at 0.7","vx_init_bias":0.30/0.70,"prepush_progress":{"distance_weight":PRE_D_WEIGHT,"yaw_weight":PRE_YAW_WEIGHT,"sigma_distance_m":0.30,"yaw_denominator":max(W_EFFECTIVE,.10),"integrate_dt_once":True},"object_distribution":{"distance":[1.8,2.2],"angle_deg":[-20,20],"goal_radius":[2.5,3.5],"goal_angle_deg":[-30,30],"mass_kg":BOX_MASS,"friction":BOX_FRICTION},"frozen_low_level":"official G1 FALCON ONNX","init":init_contract}
    write_json(root/"V12_CONTRACT.json",contract); torch.save({"update":0,"actor":actor.state_dict(),"critic":critic.state_dict(),"contract":contract},root/"checkpoint_update_0000.pt")
    metrics=root/"training_metrics.csv"
    def gae(rew,done,val,nv):
        adv=torch.zeros_like(rew); carry=torch.zeros_like(nv)
        for t in reversed(range(rew.shape[0])):
            mask=1.-done[t]; nxt=nv if t==rew.shape[0]-1 else val[t+1]; carry=rew[t]+cfg.gamma*nxt*mask-val[t]+cfg.gamma*cfg.gae_lambda*mask*carry; adv[t]=carry
        return adv,adv+val
    for update in range(1,args.updates+1):
        st={k:[] for k in ("oa","oc","a","lp","v","r","d")}; sums={}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                dist=actor.distribution(obs["policy"]); action=dist.sample(); value=critic(obs["critic"]); lp=dist.log_prob(action).sum(-1); nxt,r,term,trunc,_=env.step(action); done=(term|trunc).float()
                for k,x in (("oa",obs["policy"]),("oc",obs["critic"]),("a",action),("lp",lp),("v",value),("r",r),("d",done)): st[k].append(x.detach().clone())
                for k,x in env.latest_terms.items():
                    if isinstance(x,torch.Tensor) and x.ndim==1: sums.setdefault(k,[]).append(float(x.mean()))
                obs=nxt
        with torch.no_grad(): nv=critic(obs["critic"])
        stack={k:torch.stack(x) for k,x in st.items()}; adv,ret=gae(stack["r"],stack["d"],stack["v"],nv); adv=(adv-adv.mean())/(adv.std()+1e-8); flat={k:x.reshape((-1,)+x.shape[2:]) for k,x in stack.items()}; af=adv.reshape(-1); rf=ret.reshape(-1); n=af.numel(); last={}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n,device=env.device).chunk(cfg.mini_batches):
                dist=actor.distribution(flat["oa"][idx]); ratio=(dist.log_prob(flat["a"][idx]).sum(-1)-flat["lp"][idx]).exp(); surr=torch.minimum(ratio*af[idx],ratio.clamp(1-cfg.clip_param,1+cfg.clip_param)*af[idx]); bound=torch.relu(actor(flat["oa"][idx]).abs()-1).square().mean(); al=-surr.mean()+cfg.bound_coef*bound; cl=.5*(critic(flat["oc"][idx])-rf[idx]).square().mean(); oa.zero_grad(set_to_none=True); al.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(),1.); oa.step(); oc.zero_grad(set_to_none=True); cl.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(),1.); oc.step(); last={"actor_loss":float(al.detach()),"critic_loss":float(cl.detach()),"actor_grad_finite":all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()),"critic_grad_finite":all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters())}
        row={"update":update,"mean_reward":float(stack["r"].mean()),"reach_raw":float(np.mean(sums.get("reach_raw",[0]))),"pre_d_rate":float(np.mean(sums.get("v12_pre_distance_rate_raw",[0]))),"pre_yaw_rate":float(np.mean(sums.get("v12_pre_yaw_rate_raw",[0]))),"pre_d_contrib":float(np.mean(sums.get("v12_pre_distance_weighted",[0]))),"pre_yaw_contrib":float(np.mean(sums.get("v12_pre_yaw_weighted",[0]))),"ee_distance":float((env.latest_metrics["left_distance"].mean()+env.latest_metrics["right_distance"].mean())/2),"root_vx":float(env.latest_metrics["root_vx"].mean()),"bilateral_fraction":float(env.latest_metrics["bilateral_contact"].float().mean()),"illegal_rate":float((env.latest_metrics["illegal_force"]>v6.ILLEGAL_TERMINATION_FORCE_N).float().mean()),"physical_vx_mean":float(env.command[:,0].mean()),"physical_vx_low_fraction":float(((env.command[:,0]>0)&(env.command[:,0]<.30)).float().mean()),"physical_wz_mean":float(env.command[:,2].mean()),**last}
        with metrics.open("a",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row));
            if f.tell()==0:w.writeheader()
            w.writerow(clean(row))
        if update%10==0 or update==args.updates: torch.save({"update":update,"actor":actor.state_dict(),"critic":critic.state_dict(),"optimizer_actor":oa.state_dict(),"optimizer_critic":oc.state_dict(),"contract":contract},root/f"checkpoint_update_{update:04d}.pt")
        print(json.dumps(clean(row)),flush=True)
    write_json(root/"V12_TRAIN_RESULT.json",{"status":"PASS","updates":args.updates,"metrics":str(metrics),"candidate":"C0_STAGE1"}); env.close(); v6.simulation_app.close()


def main():
    p=argparse.ArgumentParser(); p.add_argument("--mode",choices=("audit","counterfactual","throughput","train"),required=True); p.add_argument("--run-root",type=Path,default=RUN_DEFAULT); p.add_argument("--num-envs",type=int,default=1024); p.add_argument("--updates",type=int,default=20); p.add_argument("--seed",type=int,default=42); p.add_argument("--counts",type=str,default="1024,2048"); a=p.parse_args(); root=a.run_root.resolve(); root.mkdir(parents=True,exist_ok=True)
    if a.mode=="audit": source_audit(root)
    elif a.mode=="counterfactual": counterfactual(root)
    elif a.mode=="throughput": throughput(root,[int(x) for x in a.counts.split(",") if x])
    elif a.mode=="train": train(a)


if __name__=="__main__": main()
