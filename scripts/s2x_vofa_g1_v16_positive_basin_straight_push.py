#!/usr/bin/env python3
"""S2X V16 positive-basin straight-push experiment.

This is intentionally a small lineage of V14 C0.  The environment and reward
are reused unchanged; the trainable high-level actor has one output only
(signed vx).  The other ten V14 action dimensions are never sampled, scored,
or differentiated by PPO and are inserted as zeros only at the environment
boundary.
"""
from __future__ import annotations

import argparse, csv, importlib.util, json, math, sys, types
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
V14 = HERE / "s2x_vofa_g1_v14_c0_goal_push.py"
V9 = HERE / "s2x_vofa_g1_v9_paper_teacher.py"
V13 = HERE / "s2x_vofa_g1_v13_contact_transition.py"


def load(path: Path, name: str):
    sp = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(sp)
    sys.modules[name] = mod
    assert sp and sp.loader
    sp.loader.exec_module(mod)
    return mod


def clean(x):
    if hasattr(x, "detach"):
        return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write(path: Path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(obj), indent=2, sort_keys=True) + "\n")


def make_vx_actor(v9):
    import torch
    from torch import nn

    class VxActor(nn.Module):
        def __init__(self):
            super().__init__()
            self.network = nn.Sequential(
                nn.Linear(53, 256), nn.ELU(),
                nn.Linear(256, 128), nn.ELU(),
                nn.Linear(128, 128), nn.ELU(),
                nn.Linear(128, 1),
            )
            self.log_std = nn.Parameter(torch.full((1,), -2.9))

        def forward(self, x):
            return self.network(x)

        def distribution(self, x):
            mean = self(x)
            return torch.distributions.Normal(mean, self.log_std.exp().expand_as(mean))

        def deterministic(self, x):
            return self(x)

    actor = VxActor()
    # Keep the final dependence on observation at 1% of normal initialization,
    # but make the fresh deterministic physical command exactly near +0.30.
    with torch.no_grad():
        last = actor.network[-1]
        last.weight.mul_(0.01)
        last.bias.fill_(0.30 / 0.70)
    return actor


def full_action(vx_raw, device):
    import torch
    a = torch.zeros((*vx_raw.shape[:-1], 11), device=device, dtype=vx_raw.dtype)
    a[..., 0:1] = vx_raw
    return a


def build_env(args, root, mode):
    paper = load(V9, f"v16_paper_{mode}")
    v9 = paper.load_v9()
    v13 = load(V13, f"v16_v13_{mode}")
    v12 = v13.load_v12(); v11 = v12.load_v11(); v10 = v11.load_v10()
    ns = types.SimpleNamespace(num_envs=args.num_envs, seed=args.seed, candidate="v11a")
    v6 = paper.import_v6_for_sim(ns, root, mode)
    env0 = v6.build_env(args.num_envs, mode)
    env = load(V14, f"v16_v14_{mode}").install_c0(
        paper.install_v9_env(env0, v6, ns, v9), v9, v6, v13, ns
    )
    return paper, v9, v13, v6, env


def contract(v9, args):
    c = v9.v9_contract_snapshot()
    c.update({
        "campaign": "S2X_VOFA_G1_V16_POSITIVE_BASIN_STRAIGHT_PUSH",
        "stage": "S0_FRONT_C0_VX_ONLY",
        "fresh_initialization": True,
        "num_envs": args.num_envs,
        "updates": args.updates,
        "action": {
            "trainable_dim": 1,
            "trainable_field": "signed_vx_norm",
            "frozen_fields": ["vy_norm", "wz_norm", "proximal_arm8"],
            "frozen_runtime_values": [0.0] * 10,
            "physical_mapping": "physical_vx=.7*raw_vx",
            "fresh_bias_raw": 0.30 / 0.70,
            "fresh_bias_physical_vx": 0.30,
            "logstd_initial": -2.9,
            "ppo_logprob_dims": 1,
        },
        "reset": {
            "side": "FRONT_CORRECT_SIDE",
            "sphere_face_gap_m": "U[0.15,0.30]",
            "box_mass_kg": 5.0,
            "box_friction": "U[0.35,0.55]",
            "goal_distance_m": "U[1.5,2.5]",
            "initial_contact": False,
        },
        "reward": {
            "base": "V14_C0_UNCHANGED",
            "contact_goal_progress_weight": 0.5,
            "generic_approach_reward": False,
            "face_reward": False,
            "velocity_target_reward": False,
            "precontact_oracle_prior": "training-only conditional; lambda=0.02, anneal after contact_rate>0.20",
        },
        "initialization": "fresh_vx_only_actor_no_V14_checkpoint_or_optimizer_resume",
    })
    return c


def gate(args):
    import torch, cv2
    out = args.run_root.resolve(); out.mkdir(parents=True, exist_ok=True)
    paper, v9, v13, v6, env = build_env(args, out, "eval")
    actor = make_vx_actor(v9).to(env.device).eval()
    obs, _ = env.reset(seed=args.seed)
    goal = env.v9_goal[0, :2].detach().cpu().numpy().copy()
    robot0 = env.robot.data.root_pos_w[0, :2].detach().cpu().numpy().copy()
    box0 = env.box.data.root_pos_w[0, :2].detach().cpu().numpy().copy()
    writers = [cv2.VideoWriter(str(out / f"GLOBAL_{s}.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 50., (640, 480)) for s in ("FRONT", "SIDE", "TOPDOWN")]
    rows=[]; robot_traj=[robot0.tolist()]; box_traj=[box0.tolist()]
    first_contact=None; first_bilateral=None; first_goal=None; cur_bil=0.; longest=0.; term=None
    steps=int(round(args.seconds/.02))
    for k in range(steps):
        with torch.no_grad():
            raw = actor.deterministic(obs["policy"])
            action = full_action(raw, env.device)
            nxt, rew, terminated, truncated, _ = env.step(action)
        t=(k+1)*.02; done=bool((terminated|truncated)[0]); met=env.latest_metrics
        l=bool(met["left_contact"][0]); r=bool(met["right_contact"][0]); bil=l and r
        illegal=float(met["illegal_force"][0]) > v6.ILLEGAL_TERMINATION_FORCE_N
        robot=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); box=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy()
        robot_traj.append(robot.tolist()); box_traj.append(box.tolist())
        gd=float(met["goal_distance"][0]); ee=.5*(float(met["left_distance"][0])+float(met["right_distance"][0]))
        if (l or r) and first_contact is None: first_contact=t
        if bil and first_bilateral is None: first_bilateral=t
        if bil: cur_bil += .02; longest=max(longest,cur_bil)
        else: cur_bil=0.
        if gd<=.30:
            if first_goal is None: first_goal=t
        if done and term is None: term=t
        imgs=paper._eval_images(env,v6,f"V16 u0 FRONT t={t:.2f}",goal,robot,box,robot_traj,box_traj)
        for w,im in zip(writers,imgs): w.write(im)
        rows.append({"step":k,"time_s":t,"raw_vx":float(raw[0,0]),"physical_vx":float(env.command[0,0]),"root_vx":float(met["root_vx"][0]),"root_x":float(robot[0]),"box_x":float(box[0]),"goal_distance":gd,"ee_distance":ee,"left_contact":l,"right_contact":r,"bilateral":bil,"illegal":illegal,"reach_raw":float(env.latest_terms["reach_raw"][0]),"push_raw":float(env.latest_terms["push_raw"][0]),"alignment_raw":float(env.latest_terms["alignment_raw"][0]),"reward":float(rew[0])})
        obs=nxt
        if done: break
    for w in writers: w.release()
    with (out/"metrics.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    initial_gd=rows[0]["goal_distance"]; final_gd=rows[-1]["goal_distance"]
    result={"case":"U0_POSITIVE_BASIN_GATE","seconds":rows[-1]["time_s"],"deterministic_mean":True,"initial_goal_distance":initial_gd,"final_goal_distance":final_gd,"goal_reduction":initial_gd-final_gd,"first_contact_s":first_contact,"first_bilateral_s":first_bilateral,"longest_bilateral_s":longest,"first_goal_zone_s":first_goal,"termination_s":term,"illegal":any(x["illegal"] for x in rows),"root_vx_mean":float(np.mean([x["root_vx"] for x in rows])),"box_displacement_m":float(rows[-1]["box_x"]-rows[0]["box_x"]),"physical_vx_mean":float(np.mean([x["physical_vx"] for x in rows])),"pass":bool(first_contact is not None and final_gd < initial_gd-0.02 and not any(x["illegal"] for x in rows)),"videos":{"front":str(out/"GLOBAL_FRONT.mp4"),"side":str(out/"GLOBAL_SIDE.mp4"),"topdown":str(out/"GLOBAL_TOPDOWN.mp4")}}
    write(out/"V16_U0_REALITY_GATE.json",result); write(out/"V16_CONTRACT.json",contract(v9,args)); torch.save({"update":0,"actor":actor.state_dict(),"contract":contract(v9,args)},out/"checkpoint_update_0000.pt")
    print(json.dumps(result,indent=2),flush=True)
    env.close(); v6.simulation_app.close()


def train(args):
    import torch
    from torch import optim
    out=args.run_root.resolve(); out.mkdir(parents=True,exist_ok=True)
    paper,v9,v13,v6,env=build_env(args,out,"train")
    actor=make_vx_actor(v9).to(env.device); critic=v9.V9Critic().to(env.device); actor.train(); critic.train()
    cfg=v9.V9PPOConfig(); opta=optim.Adam(actor.parameters(),lr=cfg.actor_lr); optc=optim.Adam(critic.parameters(),lr=cfg.critic_lr)
    con=contract(v9,args); write(out/"V16_CONTRACT.json",con); torch.save({"update":0,"actor":actor.state_dict(),"critic":critic.state_dict(),"contract":con},out/"checkpoint_update_0000.pt")
    obs,_=env.reset(seed=args.seed); metrics=out/"training_metrics.csv"; prior_lambda=0.; prior_active=False; target_raw=0.30/0.70
    def gae(r,d,v,nv):
        adv=torch.zeros_like(r); g=torch.zeros_like(nv)
        for t in reversed(range(r.shape[0])):
            mask=1-d[t]; nxt=nv if t==r.shape[0]-1 else v[t+1]; g=r[t]+cfg.gamma*nxt*mask-v[t]+cfg.gamma*cfg.gae_lambda*mask*g; adv[t]=g
        return adv,adv+v
    for u in range(1,args.updates+1):
        st={k:[] for k in ("oa","oc","a","lp","v","r","d")}; sums={}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                dist=actor.distribution(obs["policy"]); a=dist.sample(); lp=dist.log_prob(a).sum(-1); val=critic(obs["critic"]); nxt,r,term,trunc,_=env.step(full_action(a,env.device)); done=(term|trunc).float()
                for k,x in (("oa",obs["policy"]),("oc",obs["critic"]),("a",a),("lp",lp),("v",val),("r",r),("d",done)): st[k].append(x.detach().clone())
                for k,x in env.latest_terms.items():
                    if isinstance(x,torch.Tensor) and x.ndim==1: sums.setdefault(k,[]).append(float(x.mean()))
                obs=nxt
        with torch.no_grad(): nv=critic(obs["critic"])
        stack={k:torch.stack(v) for k,v in st.items()}; adv,ret=gae(stack["r"],stack["d"],stack["v"],nv); adv=(adv-adv.mean())/(adv.std()+1e-8); flat={k:v.reshape((-1,)+v.shape[2:]) for k,v in stack.items()}; af=adv.reshape(-1); rf=ret.reshape(-1); n=af.numel(); last={}
        rollout_mean_vx=float((.7*actor(flat["oa"]).detach()).mean())
        contact_rate=float(np.mean(sums.get("c0_contact",[0.])))
        if (not prior_active) and rollout_mean_vx < 0.0:
            prior_active=True; prior_lambda=.02
        if prior_active and contact_rate > .20:
            prior_lambda=max(0., prior_lambda*(1.-min(1.,(contact_rate-.20)/.20)))
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n,device=env.device).chunk(cfg.mini_batches):
                dist=actor.distribution(flat["oa"][idx]); ratio=(dist.log_prob(flat["a"][idx]).sum(-1)-flat["lp"][idx]).exp(); surr=torch.minimum(ratio*af[idx],ratio.clamp(1-cfg.clip_param,1+cfg.clip_param)*af[idx]); mu=actor(flat["oa"][idx]).squeeze(-1); bound=torch.relu(mu.abs()-1).square().mean(); prior=prior_lambda*(mu-target_raw).square().mean(); la=-surr.mean()+cfg.bound_coef*bound+prior; lc=.5*(critic(flat["oc"][idx])-rf[idx]).square().mean(); opta.zero_grad(set_to_none=True); la.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(),1.); opta.step(); optc.zero_grad(set_to_none=True); lc.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(),1.); optc.step(); last={"actor_loss":float(la.detach()),"critic_loss":float(lc.detach()),"prior_loss":float(prior.detach()),"actor_grad_finite":all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()),"critic_grad_finite":all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters())}
        row={"update":u,"mean_reward":float(stack["r"].mean()),"actor_mean_physical_vx":rollout_mean_vx,"prior_lambda":prior_lambda,"reach_raw":float(np.mean(sums.get("reach_raw",[0]))),"push_raw":float(np.mean(sums.get("push_raw",[0]))),"alignment_raw":float(np.mean(sums.get("alignment_raw",[0]))),"contact_goal_progress":float(np.mean(sums.get("contact_goal_progress_raw",[0]))),"real_contact_rate":contact_rate,"bilateral_fraction":float(np.mean(sums.get("c0_bilateral",[0]))),"goal_distance":float(env.latest_metrics["goal_distance"].mean()),"box_vx":float(env.latest_metrics["box_vx"].mean()),"root_vx":float(env.latest_metrics["root_vx"].mean()),"illegal_rate":float((env.latest_metrics["illegal_force"]>v6.ILLEGAL_TERMINATION_FORCE_N).float().mean()),**last}
        with metrics.open("a",newline="") as f:
            w=csv.DictWriter(f,fieldnames=list(row));
            if f.tell()==0:w.writeheader()
            w.writerow(clean(row))
        if u%10==0 or u==args.updates: torch.save({"update":u,"actor":actor.state_dict(),"critic":critic.state_dict(),"contract":con},out/f"checkpoint_update_{u:04d}.pt")
        print(json.dumps(clean(row)),flush=True)
    write(out/"V16_TRAIN_RESULT.json",{"status":"PASS","updates":args.updates,"num_envs":args.num_envs,"metrics":str(metrics),"prior_used":prior_active,"checkpoints":[str(p) for p in sorted(out.glob("checkpoint_update_*.pt"))]})
    env.close(); v6.simulation_app.close()


def evaluate(args):
    import torch, cv2
    out=args.run_root.resolve(); out.mkdir(parents=True,exist_ok=True)
    paper,v9,v13,v6,env=build_env(args,out,"eval")
    cp=torch.load(args.checkpoint.resolve(),map_location=env.device,weights_only=False); actor=make_vx_actor(v9).to(env.device); actor.load_state_dict(cp["actor"],strict=True); actor.eval(); obs,_=env.reset(seed=args.seed); goal=env.v9_goal[0,:2].detach().cpu().numpy().copy(); robot0=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); box0=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); writers=[cv2.VideoWriter(str(out/f"GLOBAL_{s}.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480)) for s in ("FRONT","SIDE","TOPDOWN")]; rows=[]; rt=[robot0.tolist()]; bt=[box0.tolist()]; first_contact=None; first_bil=None; success=None; longest=0.; cur=0.; term=None
    for k in range(int(round(args.seconds/.02))):
        with torch.no_grad(): raw=actor.deterministic(obs["policy"]); nxt,r,termv,trunc,_=env.step(full_action(raw,env.device))
        t=(k+1)*.02; met=env.latest_metrics; l=bool(met["left_contact"][0]); rr=bool(met["right_contact"][0]); bil=l and rr; illegal=float(met["illegal_force"][0])>v6.ILLEGAL_TERMINATION_FORCE_N; robot=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); box=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); rt.append(robot.tolist()); bt.append(box.tolist()); gd=float(met["goal_distance"][0]); ee=.5*(float(met["left_distance"][0])+float(met["right_distance"][0]));
        if (l or rr) and first_contact is None:first_contact=t
        if bil and first_bil is None:first_bil=t
        if bil:cur+=.02;longest=max(longest,cur)
        else:cur=0.
        if gd<=.30 and success is None:success=t
        if bool((termv|trunc)[0]) and term is None:term=t
        imgs=paper._eval_images(env,v6,f"V16 {args.label} t={t:.2f}",goal,robot,box,rt,bt)
        for w,im in zip(writers,imgs):w.write(im)
        rows.append({"step":k,"time_s":t,"raw_vx":float(raw[0,0]),"physical_vx":float(env.command[0,0]),"root_vx":float(met["root_vx"][0]),"goal_distance":gd,"ee_distance":ee,"left_contact":l,"right_contact":rr,"bilateral":bil,"illegal":illegal,"box_x":float(box[0]),"reach_raw":float(env.latest_terms["reach_raw"][0]),"push_raw":float(env.latest_terms["push_raw"][0]),"alignment_raw":float(env.latest_terms["alignment_raw"][0]),"reward":float(r[0])}); obs=nxt
        if bool((termv|trunc)[0]):break
    for w in writers:w.release()
    with (out/"metrics.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    result={"label":args.label,"duration_s":rows[-1]["time_s"],"initial_goal_distance":rows[0]["goal_distance"],"final_goal_distance":rows[-1]["goal_distance"],"goal_reduction_m":rows[0]["goal_distance"]-rows[-1]["goal_distance"],"first_contact_s":first_contact,"first_bilateral_s":first_bil,"longest_bilateral_s":longest,"goal_success":success is not None,"success_time_s":success,"termination_s":term,"illegal":any(x["illegal"] for x in rows),"root_vx_last5s":float(np.mean([x["root_vx"] for x in rows[-250:]])),"box_displacement_m":rows[-1]["box_x"]-rows[0]["box_x"],"videos":{"front":str(out/"GLOBAL_FRONT.mp4"),"side":str(out/"GLOBAL_SIDE.mp4"),"topdown":str(out/"GLOBAL_TOPDOWN.mp4")}}
    write(out/"summary.json",result);print(json.dumps(result,indent=2),flush=True);env.close();v6.simulation_app.close()


if __name__ == "__main__":
    ap=argparse.ArgumentParser(); ap.add_argument("--mode",choices=("gate","train","eval"),required=True); ap.add_argument("--run-root",type=Path,required=True); ap.add_argument("--checkpoint",type=Path); ap.add_argument("--seconds",type=float,default=30.); ap.add_argument("--updates",type=int,default=50); ap.add_argument("--num-envs",type=int,default=2048); ap.add_argument("--seed",type=int,default=42); ap.add_argument("--label",default="V16")
    a=ap.parse_args()
    if a.mode=="gate":gate(a)
    elif a.mode=="train":train(a)
    else:evaluate(a)
