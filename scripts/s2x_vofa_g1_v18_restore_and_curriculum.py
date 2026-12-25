#!/usr/bin/env python3
"""S2X V18: corrected baseline + FRONT positive-basin curriculum.

The runner reuses the verified V16/V9 low-level lifecycle.  It does not alter
FALCON, sphere geometry, or the frozen VOFA terms; only the two V18
training-only shaping terms are added.  Timeout transitions are bootstrap
transitions (only true termination masks GAE).
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, math, sys, types
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
V16B=HERE/'s2x_vofa_g1_v16b_contact_causal_and_ppo.py'

def load(path,name):
    sp=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(sp); sys.modules[name]=m; assert sp and sp.loader; sp.loader.exec_module(m); return m

def clean(x):
    if hasattr(x,'detach'): return clean(x.detach().cpu().tolist())
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x,(np.integer,int,bool)) or x is None or isinstance(x,str): return x
    return str(x)

def write(p,x): p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(clean(x),indent=2,sort_keys=True)+'\n')

def build(args,root,mode):
    v16=load(V16B,'v18_v16_'+mode); base=load(v16.V16P,'v18_base_'+mode); ns=types.SimpleNamespace(num_envs=args.num_envs,seed=args.seed,candidate='v11a')
    paper,v9,v13,v6,env=base.build_env(ns,root,mode); v16.install_fixed(env,args.gap,args.friction)
    import torch
    env.v18_prev_goal_distance=env.c0_prev_goal_distance.clone()
    base_reward=env._get_rewards
    def reward_v18(self):
        r=base_reward(); root_xy=self.robot.data.root_pos_w[:,:2]; box=self.box.data.root_pos_w[:,:2]
        ppre=torch.stack((self.box.data.root_pos_w[:,0]-1.0273992624769213-.15,self.box.data.root_pos_w[:,1]),dim=-1)
        delta=ppre-root_xy; dist=torch.linalg.vector_norm(delta,dim=-1); direction=delta/(dist.unsqueeze(-1)+1e-6)
        v_to=0.30*direction; vroot=self.robot.data.root_lin_vel_b[:,:2]
        contact=self.latest_metrics['c0_contact'].float()
        approach=torch.exp(-torch.linalg.vector_norm(vroot-v_to,dim=-1).square()/(.25**2))*(1.-contact)
        self.latest_terms['approach_vel_raw']=approach
        self.latest_terms['approach_vel_weighted']=approach
        self.latest_terms['goal_progress_raw']=self.latest_terms.get('contact_goal_progress_raw',torch.zeros_like(approach))
        self.latest_terms['goal_progress_weighted']=.5*self.latest_terms['goal_progress_raw']
        # reward terms are integrated over the 50-Hz control step, matching V9.
        return r + approach*0.02
    env._get_rewards=types.MethodType(reward_v18,env)
    return v16,paper,v9,v13,v6,env

def actor_model():
    import torch
    from torch import nn
    class Actor(nn.Module):
        def __init__(self):
            super().__init__(); self.network=nn.Sequential(nn.Linear(53,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,1)); self.log_std=nn.Parameter(torch.full((1,),-2.9))
        def forward(self,x): return self.network(x)
        def distribution(self,x):
            mu=self(x); return torch.distributions.Normal(mu,self.log_std.exp().expand_as(mu))
        def deterministic(self,x): return self(x)
    a=Actor()
    with torch.no_grad(): a.network[-1].weight.mul_(.01); a.network[-1].bias.fill_(.30/.70)
    return a

def full_action(raw,device):
    import torch
    out=torch.zeros((raw.shape[0],11),device=device,dtype=raw.dtype); out[:,0]=raw[:,0]; return out

def train(args):
    import torch
    from torch import optim
    root=args.run_root.resolve(); root.mkdir(parents=True,exist_ok=True)
    v16,paper,v9,v13,v6,env=build(args,root,'train'); actor=actor_model().to(env.device); critic=v9.V9Critic().to(env.device); cfg=v9.V9PPOConfig(); oa=optim.Adam(actor.parameters(),lr=cfg.actor_lr); oc=optim.Adam(critic.parameters(),lr=cfg.critic_lr)
    obs,_=env.reset(seed=args.seed)
    contract=v9.v9_contract_snapshot(); contract.update({'campaign':'S2X_VOFA_G1_V18_RESTORE_AND_CURRICULUM','stage':'C0_FRONT_POSITIVE_BASIN','fresh_initialization':True,'num_envs':args.num_envs,'updates':args.updates,'episode_length_s':30.,'timeout_bootstrap':True,'reset':{'gap_m':args.gap,'mass_kg':5.,'friction':args.friction,'fixed_front':True},'active_action_dims':['vx'],'frozen_action_dims':['vy','wz','upper8'],'vx_mapping':'physical=.7*raw','vx_initial_physical':.30,'reward_additions':{'G1_PREPUSH_APPROACH_POTENTIAL_SHAPING':False,'R_approach_vel':'exp(-||vroot-v_to_prepush||^2/.25^2), no contact, weight 1.0','R_goal_progress':'clip((dprev-dnow)/(.30*dt),-1,1), real contact only, weight .5'},'vofa_main_weights':{'reach':1.25,'push':2.5,'alignment':2.0}})
    write(root/'V18_CONTRACT.json',contract); torch.save({'update':0,'actor':actor.state_dict(),'critic':critic.state_dict(),'contract':contract},root/'checkpoint_update_0000.pt')
    metrics=root/'training_metrics.csv'
    def gae(r,d,val,nv):
        adv=torch.zeros_like(r); g=torch.zeros_like(nv)
        for t in reversed(range(r.shape[0])):
            mask=1-d[t]; nxt=nv if t==r.shape[0]-1 else val[t+1]; g=r[t]+cfg.gamma*nxt*mask-val[t]+cfg.gamma*cfg.gae_lambda*mask*g; adv[t]=g
        return adv,adv+val
    for u in range(1,args.updates+1):
        st={k:[] for k in ('oa','oc','a','lp','v','r','d')}; sums={}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                dist=actor.distribution(obs['policy']); ac=dist.sample(); lp=dist.log_prob(ac).sum(-1); val=critic(obs['critic']); nxt,r,term,trunc,_=env.step(full_action(ac,env.device)); done=term.float() # timeout bootstrap
                for k,x in (('oa',obs['policy']),('oc',obs['critic']),('a',ac),('lp',lp),('v',val),('r',r),('d',done)): st[k].append(x.detach().clone())
                for k,x in env.latest_terms.items():
                    if isinstance(x,torch.Tensor) and x.ndim==1: sums.setdefault(k,[]).append(float(x.mean()))
                obs=nxt
        with torch.no_grad(): nv=critic(obs['critic'])
        stack={k:torch.stack(v) for k,v in st.items()}; adv,ret=gae(stack['r'],stack['d'],stack['v'],nv); adv=(adv-adv.mean())/(adv.std()+1e-8); flat={k:v.reshape((-1,)+v.shape[2:]) for k,v in stack.items()}; af=adv.reshape(-1); rf=ret.reshape(-1); n=af.numel(); last={}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n,device=env.device).chunk(cfg.mini_batches):
                dist=actor.distribution(flat['oa'][idx]); ratio=(dist.log_prob(flat['a'][idx]).sum(-1)-flat['lp'][idx]).exp(); surr=torch.minimum(ratio*af[idx],ratio.clamp(1-cfg.clip_param,1+cfg.clip_param)*af[idx]); mu=actor(flat['oa'][idx]); bound=torch.relu(mu.abs()-1).square().mean(); la=-surr.mean()+cfg.bound_coef*bound; lc=.5*(critic(flat['oc'][idx])-rf[idx]).square().mean(); oa.zero_grad(set_to_none=True);la.backward();torch.nn.utils.clip_grad_norm_(actor.parameters(),1.);oa.step();oc.zero_grad(set_to_none=True);lc.backward();torch.nn.utils.clip_grad_norm_(critic.parameters(),1.);oc.step();last={'actor_loss':float(la.detach()),'critic_loss':float(lc.detach()),'actor_grad_finite':all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()),'critic_grad_finite':all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters()),'timeout_count':int(trunc.sum())}
        met=env.latest_metrics; row={'update':u,'mean_reward':float(stack['r'].mean()),'actor_mean_physical_vx':float(.7*actor(obs['policy']).detach()[:,0].mean()),'reach_raw':float(np.mean(sums.get('reach_raw',[0]))),'push_raw':float(np.mean(sums.get('push_raw',[0]))),'alignment_raw':float(np.mean(sums.get('alignment_raw',[0]))),'approach_vel_raw':float(np.mean(sums.get('approach_vel_raw',[0]))),'goal_progress_raw':float(np.mean(sums.get('contact_goal_progress_raw',[0]))),'real_contact_rate':float(met['c0_contact'].float().mean()),'bilateral_fraction':float(met['c0_bilateral'].float().mean()),'goal_distance':float(met['goal_distance'].mean()),'box_vx':float(met['box_vx'].mean()),'root_vx':float(met['root_vx'].mean()),'illegal_rate':float((met['illegal_force']>v6.ILLEGAL_TERMINATION_FORCE_N).float().mean()),**last}
        with metrics.open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));
            if f.tell()==0:w.writeheader()
            w.writerow(clean(row))
        if u%10==0 or u==args.updates: torch.save({'update':u,'actor':actor.state_dict(),'critic':critic.state_dict(),'contract':contract},root/f'checkpoint_update_{u:04d}.pt')
        print(json.dumps(clean(row)),flush=True)
    write(root/'V18_TRAIN_RESULT.json',{'status':'PASS','updates':args.updates,'metrics':str(metrics),'checkpoints':[str(x) for x in sorted(root.glob('checkpoint_update_*.pt'))]}); env.close();v6.simulation_app.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,required=True); ap.add_argument('--num-envs',type=int,default=4096); ap.add_argument('--updates',type=int,default=150); ap.add_argument('--gap',type=float,default=.25); ap.add_argument('--friction',type=float,default=.15); ap.add_argument('--seed',type=int,default=42); train(ap.parse_args())
