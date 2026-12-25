#!/usr/bin/env python3
"""V14 C0: front-side, near-face, goal-progress-only adaptation.

This file is intentionally isolated from V13's face/acquisition reward.  It
reuses only the verified V9 observation/PD lifecycle and adds the one
real-contact goal-progress term requested by V14.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, math, sys, types
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
V9_PATH=HERE/'s2x_vofa_g1_v9_paper_teacher.py'
V13_PATH=HERE/'s2x_vofa_g1_v13_contact_transition.py'
def load(path,name):
    sp=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(sp); sys.modules[name]=m; sp.loader.exec_module(m); return m

def clean(x):
    if hasattr(x,'detach'): return clean(x.detach().cpu().tolist())
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(tuple,list)): return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x,(np.integer,int,bool)) or x is None or isinstance(x,str): return x
    return str(x)
def write(path,obj): path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(clean(obj),indent=2,sort_keys=True)+'\n')

def install_c0(env, v9, v6, v13, args):
    import torch
    env.cfg.episode_length_s=30.0
    env.c0_prev_goal_distance=torch.zeros(env.num_envs,device=env.device)
    env.c0_first_contact=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    env.c0_purposeful=torch.zeros(env.num_envs,device=env.device,dtype=torch.bool)
    env.c0_contact_time=torch.zeros(env.num_envs,device=env.device)
    env.c0_episode_steps=torch.zeros(env.num_envs,device=env.device,dtype=torch.long)
    base_reset=env._reset_idx
    def reset_c0(self, env_ids=None):
        if env_ids is None: ids=torch.arange(self.num_envs,device=self.device,dtype=torch.long)
        else: ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long).reshape(-1)
        base_reset(ids)
        n=ids.numel(); rng=self.v9_rng
        gap=rng.uniform(.15,.30,n); bx=1.0273992624769213+gap
        gx=bx+rng.uniform(1.5,2.5,n)
        origins=self.scene.env_origins[ids]
        root=self.box.data.default_root_state[ids].clone(); root[:,:3]=origins+torch.as_tensor(np.stack([bx,np.zeros(n),np.full(n,.4)],axis=-1),device=self.device,dtype=root.dtype); root[:,3:7]=root.new_tensor([1.,0.,0.,0.]); root[:,7:]=0.
        self.box.write_root_pose_to_sim(root[:,:7],ids); self.box.write_root_velocity_to_sim(torch.zeros(n,6,device=self.device),ids)
        self.v9_mass[ids]=5.; self.v9_friction[ids]=torch.as_tensor(rng.uniform(.35,.55,n),device=self.device,dtype=torch.float32)
        self.v9_goal[ids]=origins+torch.as_tensor(np.stack([gx,np.zeros(n),np.full(n,.4)],axis=-1),device=self.device,dtype=root.dtype); self.goal_world[ids]=self.v9_goal[ids]
        self.box.write_data_to_sim(); self.v9_set_load(ids); self.box.write_data_to_sim()
        self.v9_previous_raw[ids]=0.; self.v9_previous_physical[ids]=0.; self.raw_high_action[ids]=0.; self.physical_high_action[ids]=0.; self.previous_physical_high_action[ids]=0.; self.native_action[ids]=0.; self.native_history[ids]=0.
        self.c0_prev_goal_distance[ids]=torch.linalg.vector_norm(self.v9_goal[ids]-self.box.data.root_pos_w[ids],dim=-1)
        self.c0_first_contact[ids]=False; self.c0_purposeful[ids]=False; self.c0_contact_time[ids]=0.; self.c0_episode_steps[ids]=0
    env._reset_idx=types.MethodType(reset_c0,env)
    base_reward=env._get_rewards
    def reward_c0(self):
        r=base_reward(); box=self.box.data.root_pos_w; gd=torch.linalg.vector_norm(self.v9_goal-box,dim=-1)
        m=self._box_contact_matrix(); pair=m[:,[self.left_contact_id,self.right_contact_id]]; fn=torch.linalg.vector_norm(pair,dim=-1); any_contact=fn.amax(-1)>.25; bil=(fn[:,0]>.25)&(fn[:,1]>.25)
        prog=torch.clamp((self.c0_prev_goal_distance-gd)/(.30*.02),-1.,1.)*any_contact.float()
        self.c0_prev_goal_distance=gd.detach()
        # Front-only purposeful criterion: correct front corridor and heading.
        ppre=torch.stack((box[:,0]-1.0273992624769213-.15,box[:,1]),dim=-1); dpre=torch.linalg.vector_norm(self.robot.data.root_pos_w[:,:2]-ppre,dim=-1); yaw=self.robot.data.root_quat_w; w,x,y,z=yaw.unbind(-1); ry=torch.atan2(2*(w*z+x*y),1-2*(y*y+z*z)); yawerr=torch.abs(torch.atan2(torch.sin(-ry),torch.cos(-ry))); purposeful=any_contact&(dpre<.4)&(yawerr<math.radians(20.))
        self.c0_first_contact |= any_contact; self.c0_purposeful |= purposeful; self.c0_contact_time += any_contact.float()*.02; self.c0_episode_steps += 1
        self.latest_terms['contact_goal_progress_raw']=prog; self.latest_terms['contact_goal_progress_weighted']=.5*prog; self.latest_terms['r_track_removed']=torch.zeros_like(prog)
        self.latest_metrics.update({'c0_contact':any_contact,'c0_bilateral':bil,'c0_purposeful':purposeful,'c0_goal_progress':prog,'goal_distance':gd,'box_vx':self.box.data.root_lin_vel_w[:,0],'root_vx':self.robot.data.root_lin_vel_b[:,0]})
        return r+.5*prog*.02
    env._get_rewards=types.MethodType(reward_c0,env)
    return env

def train(args):
    import torch
    from torch import optim
    out=args.run_root.resolve(); out.mkdir(parents=True,exist_ok=True)
    paper=load(V9_PATH,'v14c0_paper'); v9=paper.load_v9(); v13=load(V13_PATH,'v14c0_v13'); v12=v13.load_v12(); v11=v12.load_v11(); v10=v11.load_v10();
    ns=types.SimpleNamespace(num_envs=args.num_envs,seed=args.seed,candidate='v11a'); v6= paper.import_v6_for_sim(ns,out,'train'); env=install_c0(paper.install_v9_env(v6.build_env(args.num_envs,'train'),v6,ns,v9),v9,v6,v13,args)
    import torch
    env.reset(seed=args.seed)
    actor=v13.make_stage_b_actor(v9).to(env.device); critic=v9.V9Critic().to(env.device); cfg=v9.V9PPOConfig(); oa=optim.Adam(actor.parameters(),lr=cfg.actor_lr); oc=optim.Adam(critic.parameters(),lr=cfg.critic_lr)
    contract=v9.v9_contract_snapshot(); contract.update({'campaign':'S2X_VOFA_G1_V14_GOAL_AWARE_REVERSE_CURRICULUM','stage':'C0_FRONT_NEAR_FACE','fresh_initialization':True,'num_envs':args.num_envs,'updates':args.updates,'reset':{'side':'FRONT_CORRECT_SIDE','sphere_face_gap_m':'U[0.15,0.30]','box_mass_kg':5.,'box_friction':'U[0.35,0.55]','goal_distance_m':'U[1.5,2.5]','initial_contact':False},'reward':{'base':'VOFA_reach_push_alignment_auxiliary','head_tracking':'REMOVED_AS_VISION_COUPLED_TERM','contact_goal_progress':'clip((goal_dist_prev-goal_dist_now)/(0.30*dt),-1,1) only real sphere-box contact','contact_goal_progress_weight':.5,'generic_approach_reward':False,'face_reward':False,'velocity_target_reward':False,'r_track':'REMOVED'},'initialization':'official_V9_architecture_fresh_no_optimizer_resume'})
    write(out/'V14_C0_CONTRACT.json',contract); torch.save({'update':0,'actor':actor.state_dict(),'critic':critic.state_dict(),'contract':contract},out/'checkpoint_update_0000.pt'); metrics=out/'training_metrics.csv'; obs,_=env.reset(seed=args.seed)
    def gae(r,d,val,nv):
        adv=torch.zeros_like(r); g=torch.zeros_like(nv)
        for t in reversed(range(r.shape[0])):
            mask=1-d[t]; nxt=nv if t==r.shape[0]-1 else val[t+1]; g=r[t]+cfg.gamma*nxt*mask-val[t]+cfg.gamma*cfg.gae_lambda*mask*g; adv[t]=g
        return adv,adv+val
    for u in range(1,args.updates+1):
        st={k:[] for k in ('oa','oc','a','lp','v','r','d')}; sums={}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                dist=actor.distribution(obs['policy']); ac=dist.sample(); lp=dist.log_prob(ac).sum(-1); val=critic(obs['critic']); nxt,r,term,trunc,_=env.step(ac); done=(term|trunc).float()
                for k,x in (('oa',obs['policy']),('oc',obs['critic']),('a',ac),('lp',lp),('v',val),('r',r),('d',done)): st[k].append(x.detach().clone())
                for k,x in env.latest_terms.items():
                    if isinstance(x,torch.Tensor) and x.ndim==1: sums.setdefault(k,[]).append(float(x.mean()))
                obs=nxt
        with torch.no_grad(): nv=critic(obs['critic'])
        stack={k:torch.stack(v) for k,v in st.items()}; adv,ret=gae(stack['r'],stack['d'],stack['v'],nv); adv=(adv-adv.mean())/(adv.std()+1e-8); flat={k:v.reshape((-1,)+v.shape[2:]) for k,v in stack.items()}; af=adv.reshape(-1); rf=ret.reshape(-1); n=af.numel(); last={}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n,device=env.device).chunk(cfg.mini_batches):
                dist=actor.distribution(flat['oa'][idx]); ratio=(dist.log_prob(flat['a'][idx]).sum(-1)-flat['lp'][idx]).exp(); surr=torch.minimum(ratio*af[idx],ratio.clamp(1-cfg.clip_param,1+cfg.clip_param)*af[idx]); bound=torch.relu(actor(flat['oa'][idx]).abs()-1).square().mean(); la=-surr.mean()+cfg.bound_coef*bound; lc=.5*(critic(flat['oc'][idx])-rf[idx]).square().mean(); oa.zero_grad(set_to_none=True); la.backward(); torch.nn.utils.clip_grad_norm_(actor.parameters(),1.); oa.step(); oc.zero_grad(set_to_none=True); lc.backward(); torch.nn.utils.clip_grad_norm_(critic.parameters(),1.); oc.step(); last={'actor_loss':float(la.detach()),'critic_loss':float(lc.detach()),'actor_grad_finite':all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()),'critic_grad_finite':all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters())}
        row={'update':u,'mean_reward':float(stack['r'].mean()),'reach_raw':float(np.mean(sums.get('reach_raw',[0]))),'push_raw':float(np.mean(sums.get('push_raw',[0]))),'alignment_raw':float(np.mean(sums.get('alignment_raw',[0]))),'contact_goal_progress':float(np.mean(sums.get('contact_goal_progress_raw',[0]))),'purposeful_contact_rate':float(np.mean(sums.get('c0_purposeful',[0]))),'real_contact_rate':float(np.mean(sums.get('c0_contact',[0]))),'bilateral_fraction':float(np.mean(sums.get('c0_bilateral',[0]))),'goal_distance':float(env.latest_metrics['goal_distance'].mean()),'box_vx':float(env.latest_metrics['box_vx'].mean()),'root_vx':float(env.latest_metrics['root_vx'].mean()),'illegal_rate':float((env.latest_metrics['illegal_force']>v6.ILLEGAL_TERMINATION_FORCE_N).float().mean()),**last}
        with metrics.open('a',newline='') as f: w=csv.DictWriter(f,fieldnames=list(row));
        with metrics.open('a',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(row));
            if f.tell()==0:w.writeheader()
            w.writerow(clean(row))
        if u in (10,20): torch.save({'update':u,'actor':actor.state_dict(),'critic':critic.state_dict(),'contract':contract},out/f'checkpoint_update_{u:04d}.pt')
        print(json.dumps(clean(row)),flush=True)
    write(out/'V14_C0_TRAIN_RESULT.json',{'status':'PASS','updates':args.updates,'metrics':str(metrics),'checkpoints':[str(out/f'checkpoint_update_{u:04d}.pt') for u in (0,10,20)]}); env.close(); v6.simulation_app.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,required=True); ap.add_argument('--num-envs',type=int,default=2048); ap.add_argument('--updates',type=int,default=20); ap.add_argument('--seed',type=int,default=42); train(ap.parse_args())
