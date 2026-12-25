#!/usr/bin/env python3
"""V16B contact-causal probes and vx+upper8 PPO.

The V14 C0 reward and low-level lifecycle are reused without modification.
Only the reset distance/friction and active high-level action dimensions are
changed as specified by S2X_VOFA_G1_V16B_CONTACT_CAUSAL_AND_PPO.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, math, sys, types
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
V16P=HERE/'s2x_vofa_g1_v16_positive_basin_straight_push.py'

def load(p,n):
    sp=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(sp); sys.modules[n]=m; sp.loader.exec_module(m); return m

def clean(x):
    if hasattr(x,'detach'): return clean(x.detach().cpu().tolist())
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x,(np.integer,int,bool)) or x is None or isinstance(x,str): return x
    return str(x)

def write(p,x): p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(clean(x),indent=2,sort_keys=True)+'\n')

def install_fixed(env, gap, friction):
    import torch, types
    base=env._reset_idx
    env.v16b_gap=float(gap); env.v16b_friction=float(friction)
    def reset_fixed(self, env_ids=None):
        if env_ids is None: ids=torch.arange(self.num_envs,device=self.device,dtype=torch.long)
        else: ids=torch.as_tensor(env_ids,device=self.device,dtype=torch.long).reshape(-1)
        base(ids)
        old_box=self.box.data.root_pos_w[ids].clone(); old_goal=self.v9_goal[ids].clone(); delta=old_goal-old_box
        n=ids.numel(); origins=self.scene.env_origins[ids]
        root=self.box.data.default_root_state[ids].clone(); root[:,:3]=origins+torch.as_tensor(np.stack([np.full(n,1.0273992624769213+self.v16b_gap),np.zeros(n),np.full(n,.4)],axis=-1),device=self.device,dtype=root.dtype); root[:,3:7]=root.new_tensor([1.,0.,0.,0.]); root[:,7:]=0.
        self.box.write_root_pose_to_sim(root[:,:7],ids); self.box.write_root_velocity_to_sim(torch.zeros(n,6,device=self.device),ids)
        self.v9_mass[ids]=5.; self.v9_friction[ids]=self.v16b_friction
        self.v9_goal[ids]=root[:,:3]+delta; self.goal_world[ids]=self.v9_goal[ids]
        self.box.write_data_to_sim(); self.v9_set_load(ids); self.box.write_data_to_sim(); self.c0_prev_goal_distance[ids]=torch.linalg.vector_norm(self.v9_goal[ids]-self.box.data.root_pos_w[ids],dim=-1); self.c0_first_contact[ids]=False; self.c0_purposeful[ids]=False; self.c0_contact_time[ids]=0.; self.c0_episode_steps[ids]=0
    env._reset_idx=types.MethodType(reset_fixed,env)
    return env

def make_actor():
    import torch
    from torch import nn
    class Actor(nn.Module):
        def __init__(self):
            super().__init__(); self.network=nn.Sequential(nn.Linear(53,256),nn.ELU(),nn.Linear(256,128),nn.ELU(),nn.Linear(128,128),nn.ELU(),nn.Linear(128,9)); self.log_std=nn.Parameter(torch.full((9,),-2.9))
        def forward(self,x): return self.network(x)
        def distribution(self,x):
            m=self(x); return torch.distributions.Normal(m,self.log_std.exp().expand_as(m))
        def deterministic(self,x): return self(x)
    a=Actor()
    with torch.no_grad():
        a.network[-1].weight.mul_(.01); a.network[-1].bias.zero_(); a.network[-1].bias[0]=.30/.70
    return a

def full_action(a,device):
    import torch
    out=torch.zeros((a.shape[0],11),device=device,dtype=a.dtype); out[:,0]=a[:,0]; out[:,3:11]=a[:,1:9]; return out

def names(v6):
    return tuple(getattr(v6,'BOX_CONTACT_NAMES',()))

def probe_case(env,paper,v6,raw_vx,out,seconds=5.):
    import torch, cv2
    label=f"gap_{env.v16b_gap:.2f}_friction_{env.v16b_friction:.2f}".replace('.','p'); od=out/label; od.mkdir(parents=True,exist_ok=True)
    obs,_=env.reset(seed=42); goal=env.v9_goal[0,:2].detach().cpu().numpy().copy(); robot0=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); box0=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); writers=[cv2.VideoWriter(str(od/f'GLOBAL_{s}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)) for s in ('FRONT','SIDE','TOPDOWN')]
    rows=[]; rt=[robot0.tolist()]; bt=[box0.tolist()]; fl=fr=fb=None; cur=longest=0.; term=None; first_illegal=None; illegal_link=None; nnames=names(v6)
    steps=int(round(seconds/.02));
    for k in range(steps):
        a=torch.zeros((1,11),device=env.device); a[0,0]=raw_vx/.70
        with torch.no_grad(): nxt,r,te,tr,_=env.step(a)
        t=(k+1)*.02; met=env.latest_metrics; l=bool(met['left_contact'][0]); rr=bool(met['right_contact'][0]); bil=l and rr; ill=float(met['illegal_force'][0])>v6.ILLEGAL_TERMINATION_FORCE_N
        robot=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); box=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); rt.append(robot.tolist()); bt.append(box.tolist()); gd=float(met['goal_distance'][0]);
        if l and fl is None: fl=t
        if rr and fr is None: fr=t
        if bil and fb is None: fb=t
        if bil:cur+=.02;longest=max(longest,cur)
        else:cur=0.
        if ill and first_illegal is None:
            first_illegal=t
            try:
                mat=env._box_contact_matrix()[0].detach().cpu().numpy(); ids=env.illegal_ids.detach().cpu().numpy(); vals=np.linalg.norm(mat[ids],axis=1); j=int(np.argmax(vals)); illegal_link=nnames[int(ids[j])] if nnames else f'id_{int(ids[j])}'
            except Exception: illegal_link='UNAVAILABLE'
        imgs=paper._eval_images(env,v6,f"V16B {label} t={t:.2f}",goal,robot,box,rt,bt)
        for w,im in zip(writers,imgs):w.write(im)
        rows.append({'step':k,'time_s':t,'physical_vx':float(env.command[0,0]),'root_vx':float(met['root_vx'][0]),'box_vx':float(met['box_vx'][0]),'goal_distance':gd,'left_contact':l,'right_contact':rr,'bilateral':bil,'left_force':float(met['left_force'][0]),'right_force':float(met['right_force'][0]),'illegal':ill,'illegal_force':float(met['illegal_force'][0]),'illegal_link':illegal_link or '' ,'box_x':float(box[0])}); obs=nxt
        if bool((te|tr)[0]): term=t; break
    for w in writers:w.release()
    with (od/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    valid=rows[:-1] if rows and rows[-1]['illegal'] else rows; last=valid[-1] if valid else rows[-1]
    result={'gap_m':env.v16b_gap,'friction':env.v16b_friction,'duration_s':rows[-1]['time_s'],'first_left_contact_s':fl,'first_right_contact_s':fr,'first_bilateral_s':fb,'bilateral_duration_s':longest,'first_illegal_s':first_illegal,'first_illegal_link':illegal_link,'peak_left_force_N':max((x['left_force'] for x in rows),default=0.),'peak_right_force_N':max((x['right_force'] for x in rows),default=0.),'initial_goal_distance_m':rows[0]['goal_distance'],'last_valid_goal_distance_m':last['goal_distance'],'box_goal_progress_m':rows[0]['goal_distance']-last['goal_distance'],'box_displacement_m':last['box_x']-rows[0]['box_x'],'termination_s':term,'front_video':str(od/'GLOBAL_FRONT.mp4'),'side_video':str(od/'GLOBAL_SIDE.mp4'),'metrics':str(od/'metrics.csv')}
    write(od/'summary.json',result); return result

def probes(args):
    out=args.run_root.resolve()/"probes"; out.mkdir(parents=True,exist_ok=True); v16=load(V16P,'v16b_base_probe'); ns=types.SimpleNamespace(num_envs=1,seed=42,candidate='v11a'); paper,v9,v13,v6,env=v16.build_env(ns,out,'eval'); install_fixed(env,.25,.15); results=[]
    for gap in (.25,.60,1.00):
        for fr in (.15,.45):
            env.v16b_gap=gap; env.v16b_friction=fr; results.append(probe_case(env,paper,v6,.30,out,args.seconds))
    write(out/'V16B_PROBE_SUMMARY.json',{'cases':results}); print(json.dumps(results,indent=2),flush=True); env.close(); v6.simulation_app.close()

def train(args):
    import torch
    from torch import optim
    out=args.run_root.resolve()/"ppo"; out.mkdir(parents=True,exist_ok=True); v16=load(V16P,'v16b_base_train'); ns=types.SimpleNamespace(num_envs=args.num_envs,seed=42,candidate='v11a'); paper,v9,v13,v6,env=v16.build_env(ns,out,'train'); install_fixed(env,args.gap,args.friction); actor=make_actor().to(env.device); critic=v9.V9Critic().to(env.device); cfg=v9.V9PPOConfig(); oa=optim.Adam(actor.parameters(),lr=cfg.actor_lr);oc=optim.Adam(critic.parameters(),lr=cfg.critic_lr); obs,_=env.reset(seed=42); con=v9.v9_contract_snapshot(); con.update({'campaign':'S2X_VOFA_G1_V16B_CONTACT_CAUSAL_AND_PPO','active_action_dims':['vx','upper8'],'frozen_action_dims':['vy','wz'],'reset_gap_m':args.gap,'reset_friction':args.friction,'reward':'V14_C0_UNCHANGED','fresh_initialization':True}); write(out/'V16B_CONTRACT.json',con); torch.save({'update':0,'actor':actor.state_dict(),'critic':critic.state_dict(),'contract':con},out/'checkpoint_update_0000.pt'); metrics=out/'training_metrics.csv'; target_raw=.30/.70; prior_lambda=0.; prior=False
    def gae(r,d,v,nv):
        # GAE accumulator is a vector over environments, not rollout timesteps.
        adv=torch.zeros_like(r);g=torch.zeros_like(nv)
        for t in reversed(range(r.shape[0])):
            mask=1-d[t];nxt=nv if t==r.shape[0]-1 else v[t+1]
            g=r[t]+cfg.gamma*nxt*mask-v[t]+cfg.gamma*cfg.gae_lambda*mask*g
            adv[t]=g
        return adv,adv+v
    for u in range(1,args.updates+1):
        st={k:[] for k in ('oa','oc','a','lp','v','r','d')}; sums={}
        with torch.no_grad():
            for _ in range(cfg.horizon):
                dist=actor.distribution(obs['policy']); a=dist.sample(); lp=dist.log_prob(a).sum(-1); val=critic(obs['critic']); nxt,r,te,tr,_=env.step(full_action(a,env.device)); done=te.float()  # time-limit truncation bootstraps; only true termination masks GAE;
                for k,x in (('oa',obs['policy']),('oc',obs['critic']),('a',a),('lp',lp),('v',val),('r',r),('d',done)):st[k].append(x.detach().clone())
                for k,x in env.latest_terms.items():
                    if isinstance(x,torch.Tensor) and x.ndim==1:sums.setdefault(k,[]).append(float(x.mean()))
                obs=nxt
        with torch.no_grad():nv=critic(obs['critic'])
        stack={k:torch.stack(v) for k,v in st.items()};adv,ret=gae(stack['r'],stack['d'],stack['v'],nv);adv=(adv-adv.mean())/(adv.std()+1e-8);flat={k:v.reshape((-1,)+v.shape[2:]) for k,v in stack.items()};af=adv.reshape(-1);rf=ret.reshape(-1);n=af.numel(); mean_vx=float((.7*actor(flat['oa']).detach()[:,0]).mean()); contact=float(np.mean(sums.get('c0_contact',[0.])))
        if not prior and mean_vx<0:prior=True;prior_lambda=.02
        if prior and contact>.20:prior_lambda=max(0.,prior_lambda*(1.-min(1.,(contact-.20)/.20)))
        last={}
        for _ in range(cfg.mini_epochs):
            for idx in torch.randperm(n,device=env.device).chunk(cfg.mini_batches):
                dist=actor.distribution(flat['oa'][idx]);ratio=(dist.log_prob(flat['a'][idx]).sum(-1)-flat['lp'][idx]).exp();surr=torch.minimum(ratio*af[idx],ratio.clamp(1-cfg.clip_param,1+cfg.clip_param)*af[idx]);mu=actor(flat['oa'][idx]);bound=torch.relu(mu.abs()-1).square().mean();prior_loss=prior_lambda*(mu[:,0]-target_raw).square().mean();la=-surr.mean()+cfg.bound_coef*bound+prior_loss;lc=.5*(critic(flat['oc'][idx])-rf[idx]).square().mean();oa.zero_grad(set_to_none=True);la.backward();torch.nn.utils.clip_grad_norm_(actor.parameters(),1.);oa.step();oc.zero_grad(set_to_none=True);lc.backward();torch.nn.utils.clip_grad_norm_(critic.parameters(),1.);oc.step();last={'actor_loss':float(la.detach()),'critic_loss':float(lc.detach()),'prior_lambda':prior_lambda,'prior_loss':float(prior_loss.detach()),'actor_grad_finite':all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in actor.parameters()),'critic_grad_finite':all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in critic.parameters())}
        row={'update':u,'mean_reward':float(stack['r'].mean()),'actor_mean_vx':mean_vx,'real_contact_rate':contact,'bilateral_fraction':float(np.mean(sums.get('c0_bilateral',[0.]))),'goal_distance':float(env.latest_metrics['goal_distance'].mean()),'box_vx':float(env.latest_metrics['box_vx'].mean()),'root_vx':float(env.latest_metrics['root_vx'].mean()),'illegal_rate':float((env.latest_metrics['illegal_force']>v6.ILLEGAL_TERMINATION_FORCE_N).float().mean()),'contact_goal_progress':float(np.mean(sums.get('contact_goal_progress_raw',[0.]))),**last}
        with metrics.open('a',newline='') as f:w=csv.DictWriter(f,fieldnames=list(row)); w.writeheader() if f.tell()==0 else None; w.writerow(clean(row))
        if u%10==0 or u==args.updates:torch.save({'update':u,'actor':actor.state_dict(),'critic':critic.state_dict(),'contract':con},out/f'checkpoint_update_{u:04d}.pt')
        print(json.dumps(clean(row)),flush=True)
    write(out/'V16B_TRAIN_RESULT.json',{'status':'PASS','updates':args.updates,'prior_used':prior,'gap_m':args.gap,'friction':args.friction,'checkpoints':[str(x) for x in sorted(out.glob('checkpoint_update_*.pt'))]});env.close();v6.simulation_app.close()


def evaluate_checkpoint(args):
    import torch, cv2
    out=args.run_root.resolve(); out.mkdir(parents=True,exist_ok=True)
    v16=load(V16P,'v16b_eval_base'); ns=types.SimpleNamespace(num_envs=1,seed=args.seed,candidate='v11a')
    paper,v9,v13,v6,env=v16.build_env(ns,out,'eval'); install_fixed(env,args.gap,args.friction)
    cp=torch.load(args.checkpoint.resolve(),map_location=env.device,weights_only=False)
    actor=make_actor().to(env.device); actor.load_state_dict(cp['actor'],strict=True); actor.eval()
    obs,_=env.reset(seed=args.seed)
    goal=env.v9_goal[0,:2].detach().cpu().numpy().copy(); robot0=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); box0=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy()
    writers=[cv2.VideoWriter(str(out/f'GLOBAL_{x}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)) for x in ('FRONT','SIDE','TOPDOWN')]
    rows=[]; rt=[robot0.tolist()]; bt=[box0.tolist()]; fl=fr=fb=None; cur=longest=0.; first_illegal=None; illegal_link=None; term=None; success=None; nnames=names(v6)
    steps=int(round(min(args.seconds,30.)/.02))
    for k in range(steps):
        with torch.no_grad(): raw=actor.deterministic(obs['policy']); nxt,reward,te,tr,_=env.step(full_action(raw,env.device))
        t=(k+1)*.02; met=env.latest_metrics; l=bool(met['left_contact'][0]); rr=bool(met['right_contact'][0]); bil=l and rr; ill=float(met['illegal_force'][0])>v6.ILLEGAL_TERMINATION_FORCE_N
        robot=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); box=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); rt.append(robot.tolist()); bt.append(box.tolist()); gd=float(met['goal_distance'][0])
        if l and fl is None: fl=t
        if rr and fr is None: fr=t
        if bil and fb is None: fb=t
        if bil: cur+=.02; longest=max(longest,cur)
        else: cur=0.
        if gd<=.30 and success is None: success=t
        if ill and first_illegal is None:
            first_illegal=t
            try:
                mat=env._box_contact_matrix()[0].detach().cpu().numpy(); ids=env.illegal_ids.detach().cpu().numpy(); vals=np.linalg.norm(mat[ids],axis=1); j=int(np.argmax(vals)); illegal_link=nnames[int(ids[j])] if nnames else f'id_{int(ids[j])}'
            except Exception: illegal_link='UNAVAILABLE'
        imgs=paper._eval_images(env,v6,f'V16B {args.label} t={t:.2f}',goal,robot,box,rt,bt)
        for w,im in zip(writers,imgs): w.write(im)
        rows.append({'step':k,'time_s':t,'raw_vx':float(raw[0,0]),'physical_vx':float(.7*raw[0,0]),'root_vx':float(met['root_vx'][0]),'box_vx':float(met['box_vx'][0]),'goal_distance':gd,'ee_distance':float(.5*(met['left_distance'][0]+met['right_distance'][0])),'left_contact':l,'right_contact':rr,'bilateral':bil,'left_force':float(met['left_force'][0]),'right_force':float(met['right_force'][0]),'illegal':ill,'illegal_link':illegal_link or '','box_x':float(box[0]),'box_y':float(box[1]),'reward':float(reward[0])})
        obs=nxt
        if bool((te|tr)[0]): term=t; break
        if success is not None and t-success>=2.0: break
    for w in writers: w.release()
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    result={'label':args.label,'checkpoint':str(args.checkpoint),'deterministic_mean':True,'duration_s':rows[-1]['time_s'],'first_left_contact_s':fl,'first_right_contact_s':fr,'first_bilateral_s':fb,'bilateral_duration_s':longest,'first_illegal_s':first_illegal,'first_illegal_link':illegal_link,'peak_left_force_N':max(x['left_force'] for x in rows),'peak_right_force_N':max(x['right_force'] for x in rows),'initial_goal_distance_m':rows[0]['goal_distance'],'final_goal_distance_m':rows[-1]['goal_distance'],'box_goal_progress_m':rows[0]['goal_distance']-rows[-1]['goal_distance'],'box_displacement_m':rows[-1]['box_x']-rows[0]['box_x'],'goal_success':success is not None,'success_time_s':success,'termination_s':term,'fall_or_illegal':term is not None,'root_vx_mean':float(np.mean([x['root_vx'] for x in rows])),'box_vx_mean':float(np.mean([x['box_vx'] for x in rows])),'videos':{x.lower():str(out/f'GLOBAL_{x}.mp4') for x in ('FRONT','SIDE','TOPDOWN')},'metrics':str(out/'metrics.csv')}
    write(out/'summary.json',result); print(json.dumps(result,indent=2),flush=True); env.close(); v6.simulation_app.close()

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=('probes','train','eval'),required=True);ap.add_argument('--run-root',type=Path,required=True);ap.add_argument('--gap',type=float,default=.60);ap.add_argument('--friction',type=float,default=.15);ap.add_argument('--num-envs',type=int,default=2048);ap.add_argument('--updates',type=int,default=50);ap.add_argument('--seconds',type=float,default=30.);ap.add_argument('--seed',type=int,default=42);ap.add_argument('--checkpoint',type=Path);ap.add_argument('--label',default='eval');a=ap.parse_args()
    if a.mode=='probes':probes(a)
    elif a.mode=='train':train(a)
    else:
        if a.checkpoint is None: ap.error('--checkpoint required for eval')
        evaluate_checkpoint(a)
