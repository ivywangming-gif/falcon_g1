#!/usr/bin/env python3
"""S1W contact-gated Push-FALCON worker (H0/H1 only).

The simulator/task plumbing is inherited from the locally audited S1P physical
environment.  This worker changes only the S1W reference, canonical palm
measurement, two-stage attach timeline and residual-head PPO semantics.
"""
from __future__ import annotations
import argparse, json, math, sys, time, traceback
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[1]; FALCON=Path('/root/autodl-tmp/robotics/falcon_sandbox/FALCON')
for p in (REPO/'src', REPO/'scripts', FALCON):
    if str(p) not in sys.path: sys.path.insert(0,str(p))

def args():
    p=argparse.ArgumentParser(); p.add_argument('--phase',choices=('H0','H1'),required=True); p.add_argument('--run-root',type=Path,required=True); p.add_argument('--attach-root',type=Path,required=True); p.add_argument('--candidate',required=True); p.add_argument('--num-envs',type=int,default=128); p.add_argument('--updates',type=int,default=10); p.add_argument('--wall-seconds',type=float,default=300.); p.add_argument('--mode',choices=('audit','architecture','train','eval'),required=True); return p.parse_args()
ARGS=args(); ARGS.run_root=ARGS.run_root.resolve(); ARGS.run_root.mkdir(parents=True,exist_ok=True)

def clean(x):
    import torch
    if isinstance(x,torch.Tensor): return clean(x.detach().cpu().tolist())
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)): return float(x) if np.isfinite(x) else None
    if isinstance(x,(np.integer,int)) and not isinstance(x,bool): return int(x)
    return x if isinstance(x,(str,bool)) or x is None else str(x)
def dump(path,payload):
    t=path.with_suffix(path.suffix+'.tmp'); t.write_text(json.dumps(clean(payload),indent=2,sort_keys=True)+'\n'); t.replace(path)

attach=json.loads((ARGS.attach_root/'s1w_attach_qualification.json').read_text())
if attach.get('status')!='ATTACH_RUNTIME_PASS': raise RuntimeError('S1W_ATTACH_NOT_TRAINABLE')
by_id={x['candidate_id']:x for x in attach['selected_geometry']}
if ARGS.candidate not in by_id: raise RuntimeError('S1W_CANDIDATE_NOT_FOUND')
CANDIDATE=by_id[ARGS.candidate]

# S1P is imported only as the audited scene/container.  Supply its immutable
# seed/recipe data from this S1W candidate; its main never runs on import.
from scipy.spatial.transform import Rotation
quat=Rotation.from_matrix(np.asarray(CANDIDATE['root_rotation_world'],dtype=float)).as_quat(); quat_wxyz=[float(quat[3]),float(quat[0]),float(quat[1]),float(quat[2])]
seed={'label':ARGS.candidate,'q_full_29d':CANDIDATE['q_ref_29'],'settled':{'root_position_w_m':CANDIDATE['root_position_world_m'],'root_quaternion_wxyz':quat_wxyz,'box_state_w':[float(CANDIDATE['box_center_world_m'][0]),float(CANDIDATE['box_center_world_m'][1]),.4,1.,0.,0.,0.,0.,0.,0.,0.,0.,0.],'actual_d_m':float(CANDIDATE['eta']['d_surface_m'])}}
seed_path=ARGS.run_root/'_s1w_seed.json'; recipe_path=ARGS.run_root/'_s1w_recipe.json'; dump(seed_path,{'status':'PASS','seeds':[seed]}); dump(recipe_path,{'status':'FROZEN','common':{'ppo':{'critic_lr':3.e-4,'rollout_steps':24,'epochs':3,'minibatches':8}},'recipes':{'A':{'lower_actor_lr':0.0,'upper_actor_lr':1.e-5,'lower_behavior_anchor_weight':1.0,'lower_to_upper_lr_ratio':0.0}}})
old_argv=list(sys.argv); sys.argv=[str(REPO/'scripts/push_falcon_s1p_worker.py'),'--mode','architecture_smoke','--run-root',str(ARGS.run_root),'--seed-config',str(seed_path),'--recipe-config',str(recipe_path),'--posture',ARGS.candidate,'--recipe','A','--num-envs',str(ARGS.num_envs)]
try: import push_falcon_s1p_worker as base
finally: sys.argv=old_argv
import torch
from falcon_g1.s1w_dual_ppo import S1WDualPPO, S1PTaskAdapter
from falcon_g1.s1p_dual_ppo import make_s1p_ppo_config
from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
import cp2c_rigid_box_precontact_geometry_sanity as cp2c

class S1WEnvCfg(base.S1PEnvCfg): observation_space=base.UPPER_OBS_DIM; state_space=1024

class S1WEnv(base.S1PPushEnv):
    LOWER_SCALES=dict(base.S1PPushEnv.LOWER_SCALES)
    H0={'reference_bilateral':2.,'palm_orientation':2.,'ergonomic_elbow':1.,'fingers_down':.5,'upper_action_rate':-.02,'upper_torque_ratio':-.01,'illegal_or_fall_terminal':-10.}
    H1={'approach_bilateral':4.,'palm_orientation':2.,'ergonomic_elbow':1.,'fingers_down':.5,'both_legal_contact':5.,'box_still':2.,'box_accel_impact':-3.,'upper_action_rate':-.02,'upper_torque_ratio':-.01,'illegal_or_fall_terminal':-10.}
    def __init__(self,cfg):
        self.s1w_phase=ARGS.phase; self.s1w_candidate=CANDIDATE; super().__init__(cfg)
        raw,physical,_=physical_palmar_frame_payload(); palms=cp2c.load_calibrated_palms(raw); support=[]; normal=[]; distal=[]
        for side in ('left','right'):
            surface=np.asarray(cp2c.surface_vertices(palms[side]),dtype=np.float32); R=np.asarray(physical[side]['rotation'],dtype=np.float32); off=np.asarray(physical[side]['offset'],dtype=np.float32); local=(surface-off)@R; support.append(np.mean(surface[np.abs(local[:,0]-local[:,0].max())<=5e-4],axis=0)); normal.append(R[:,0]); distal.append(R[:,2])
        self.palm_support_local=torch.tensor(np.asarray(support),device=self.device); self.palm_normal_local=torch.tensor(np.asarray(normal),device=self.device); self.palm_distal_local=torch.tensor(np.asarray(distal),device=self.device)
        self.attach_gap=.020; self.attach_z=float(CANDIDATE['eta']['z_contact_m']); self.attach_sep=float(CANDIDATE['eta']['hand_separation_m']); self.applied_upper=torch.zeros(self.num_envs,14,device=self.device); self.previous_twist=torch.zeros(self.num_envs,3,device=self.device)
    def _palm_surface_state(self):
        box_pos,box_quat=self._box_pose(); hand_q=self.robot.data.body_quat_w[:,[self.left_hand,self.right_hand]]; hand_p=self.robot.data.body_pos_w[:,[self.left_hand,self.right_hand]]
        support=hand_p+base.s1.quat_rotate(hand_q.reshape(-1,4),self.palm_support_local.unsqueeze(0).expand(self.num_envs,-1,-1).reshape(-1,3)).reshape(self.num_envs,2,3)
        normal_w=base.s1.quat_rotate(hand_q.reshape(-1,4),self.palm_normal_local.unsqueeze(0).expand(self.num_envs,-1,-1).reshape(-1,3)).reshape(self.num_envs,2,3); distal_w=base.s1.quat_rotate(hand_q.reshape(-1,4),self.palm_distal_local.unsqueeze(0).expand(self.num_envs,-1,-1).reshape(-1,3)).reshape(self.num_envs,2,3)
        bq=box_quat[:,None,:].expand(-1,2,-1).reshape(-1,4); sb=base.s1.quat_rotate_inverse(bq,(support-box_pos[:,None,:]).reshape(-1,3)).reshape(self.num_envs,2,3); nb=base.s1.quat_rotate_inverse(bq,normal_w.reshape(-1,3)).reshape(self.num_envs,2,3); db=base.s1.quat_rotate_inverse(bq,distal_w.reshape(-1,3)).reshape(self.num_envs,2,3)
        ang=torch.rad2deg(torch.acos(nb[:,:,0].clamp(-1.,1.))); finger=torch.rad2deg(torch.acos((-db[:,:,2]).clamp(-1.,1.)))
        target_y=torch.tensor([self.attach_sep*.5,-self.attach_sep*.5],device=self.device); gap=-.70-sb[:,:,0]
        return torch.stack((gap,sb[:,:,1]-target_y,sb[:,:,2]-(self.attach_z-.40),ang),-1)[:,0],torch.stack((gap,sb[:,:,1]-target_y,sb[:,:,2]-(self.attach_z-.40),ang),-1)[:,1],ang,finger
    def _pre_physics_step(self,actions):
        self.actions=actions.clamp(-base.s1.ACTION_LIMIT,base.s1.ACTION_LIMIT); raw=self.actions[:,15:]; self.applied_upper+= (raw-self.applied_upper).clamp(-.006,.006)
        target=self.default+base.s1.ACTION_SCALE*self.actions; target[:,15:]=self.seed_upper.unsqueeze(0)+base.s1.ACTION_SCALE*self.applied_upper; target=torch.maximum(torch.minimum(target,self.q_upper),self.q_lower); self.processed_actions=target[:,self.to_isaac]
        t=self.episode_step.float()*base.CONTROL_DT; vx=torch.zeros_like(t)
        if self.s1w_phase=='H1': vx.zero_()
        self.actual_command[:,0]=vx; self.actual_command[:,1:]=0.; self.episode_step+=1
    def _upper_reward_terms(self,q,torque,force_norm,terminated):
        left,right,angles,fingers=self._palm_surface_state(); t=self.episode_step.float()*base.CONTROL_DT; gap_target=torch.full_like(t,.020)
        if self.s1w_phase=='H1': gap_target=torch.where(t<.5,gap_target,torch.where(t<1.5,.020*(1.-(t-.5)),torch.zeros_like(t)))
        def quality(x): return torch.exp(-((x[:,0]-gap_target)/.025).square()- (x[:,1]/.14).square()-(x[:,2]/.12).square())*torch.exp(-(x[:,3]/15.).square())
        ql,qr=quality(left),quality(right); h=2*ql*qr/(ql+qr+1e-6); orientation=.5*(torch.exp(-(angles[:,0]/15.).square())+torch.exp(-(angles[:,1]/15.).square())); finger=.5*(torch.exp(-(fingers[:,0]/20.).square())+torch.exp(-(fingers[:,1]/20.).square()))
        contact=force_norm[:,[self.box_left_contact_id,self.box_right_contact_id]]>base.CONTACT_THRESHOLD_N; legal=contact & (angles<=20.); both=legal.all(-1); twist=self._box_twist_B(); accel=torch.linalg.vector_norm((twist-self.previous_twist)/base.CONTROL_DT,dim=-1); self.previous_twist=twist.detach()
        uq=q[:,15:]; elbow=torch.stack((uq[:,3],uq[:,10]),-1); ergo=torch.exp(-((elbow-115.*math.pi/180.)/.35).square().mean(-1))
        terms={'reference_bilateral':h,'approach_bilateral':h,'palm_orientation':orientation,'ergonomic_elbow':ergo,'fingers_down':finger,'both_legal_contact':both.float()*(t>=1.5).float(),'box_still':torch.exp(-4.*(twist.square().sum(-1))),'box_accel_impact':accel,'upper_action_rate':(self.applied_upper-self.previous_action[:,15:]).square().mean(-1),'upper_torque_ratio':(torque[:,15:].abs()/self.effort[15:]).square().mean(-1),'illegal_or_fall_terminal':terminated.float()}
        return terms,{'box_twist':twist,'left_surface':left,'right_surface':right,'palm_angle_deg':angles,'finger_angle_deg':fingers,'hmean':h,'both_legal':both}
    def _get_rewards(self):
        super()._get_rewards(); force=self._contact_forces(); fn=torch.linalg.vector_norm(force,-1); term=getattr(self,'reset_terminated',torch.zeros(self.num_envs,dtype=torch.bool,device=self.device)).bool(); q=self.robot.data.joint_pos[:,self.to_official]; tau=self.robot.data.applied_torque[:,self.to_official]; upper,aux=self._upper_reward_terms(q,tau,fn,term); scales=self.H0 if self.s1w_phase=='H0' else self.H1; reward=self._weighted_reward(upper,scales); self.latest_rewards_dict['upper_body']=reward; self.latest_reward_terms['upper_body']=upper; self.pre_reset_telemetry.update({"upper_reward": reward, "both_legal_contact": aux["both_legal"].float()}); self.pre_reset_telemetry.update({"upper_term_" + k: v for k, v in upper.items()}); return torch.zeros_like(reward)
    def _get_dones(self):
        died,timeout=super()._get_dones()
        if self.s1w_phase=='H0':
            fn=torch.linalg.vector_norm(self._contact_forces()[:,[self.box_left_contact_id,self.box_right_contact_id]],dim=-1); died=died|(fn>base.CONTACT_THRESHOLD_N).any(-1)
        return died,timeout
    def _reset_idx(self,env_ids=None):
        super()._reset_idx(env_ids)
        if getattr(self,'_s1p_ready',False):
            if env_ids is None: env_ids=self.robot._ALL_INDICES
            self.applied_upper[env_ids]=0.; self.previous_twist[env_ids]=0.

def make():
    cfg=S1WEnvCfg(); cfg.scene.num_envs=ARGS.num_envs; cfg.seed=20260815; cfg.s1p_seed_record=seed; cfg.episode_length_s=2.5 if ARGS.phase=='H0' else 3.0
    env=S1WEnv(cfg); env.reset(seed=20260815); base.s1.assert_scene_contract(env); ad=S1PTaskAdapter(env); config=make_s1p_ppo_config(critic_lr=3e-4,rollout_steps=24,epochs=3,minibatches=8); algo=S1WDualPPO(ad,config,ARGS.run_root/'tensorboard',base.LOWER_RECOVERED,base.UPPER_RECOVERED,env.device,lower_actor_lr=0.,upper_actor_lr=1e-5,lower_anchor_weight=1.,lower_frozen=True); return env,ad,algo
def audit(env,ad,algo):
    obs=ad.reset_all(); values={}; weighted={}
    with torch.no_grad():
        for _ in range(max(1,math.ceil(4096/env.num_envs))):
            act=algo.deterministic_actions(obs); obs,_,_,_=ad.step({'actions':act})
            for group,terms in env.latest_reward_terms.items():
                scales=env.LOWER_SCALES if group=='lower_body' else (env.H0 if ARGS.phase=='H0' else env.H1)
                for name,v in terms.items(): values.setdefault(group+':'+name,[]).append(v.detach()); weighted.setdefault(group+':'+name,[]).append((float(scales.get(name,0.))*v*base.CONTROL_DT).detach())
    out={}; task=reg=0.
    for k,vs in values.items():
        a=torch.cat([x.flatten() for x in vs]); w=torch.cat([x.flatten() for x in weighted[k]]); out[k]={'raw_mean':float(a.mean()),'raw_std':float(a.std()),'raw_p50':float(a.quantile(.5)),'raw_p95':float(a.quantile(.95)),'weighted_mean':float(w.mean()),'abs_contribution':float(w.abs().mean())}
        if any(z in k for z in ('torque','action_rate','dof_vel','dof_acc','joint_limit')): reg+=out[k]['abs_contribution']
        else: task+=out[k]['abs_contribution']
    for x in out.values(): x['abs_contribution_pct']=100*x['abs_contribution']/max(task+reg,1e-9)
    payload={'status':'PASS' if reg<=.30*max(task,1e-9) else 'FAIL','phase':ARGS.phase,'env_steps':int(math.ceil(4096/env.num_envs))*env.num_envs,'terms':out,'regularization_abs':reg,'task_abs':task,'regularization_to_task':reg/max(task,1e-9)}; dump(ARGS.run_root/'s1w_reward_scale_audit.json',payload); return payload
def train(env,ad,algo):
    obs=ad.reset_all(); ck=ARGS.run_root/'checkpoints'; ck.mkdir(exist_ok=True); algo.save_checkpoint(ck/'baseline.pt',{'phase':ARGS.phase}); start=time.monotonic(); rows=[]
    for i in range(1,ARGS.updates+1):
        obs,loss=algo.train_one_iteration(obs); rows.append({'update':i,'loss':loss,'telemetry':algo.last_rollout_summary}); dump(ARGS.run_root/'latest_update.json',rows[-1]);
        if i==1: dump(ARGS.run_root/'first_real_ppo_update.json',{'status':'PASS','phase':ARGS.phase,'update':1,'loss':loss})
        if time.monotonic()-start>=ARGS.wall_seconds: break
    algo.save_checkpoint(ck/'last.pt',{'phase':ARGS.phase,'updates':len(rows)}); dump(ARGS.run_root/'train_status.json',{'status':'COMPLETE','phase':ARGS.phase,'updates':len(rows),'elapsed_s':time.monotonic()-start}); return {'status':'COMPLETE','updates':len(rows)}
def main():
    env=None
    try:
        env,ad,algo=make();
        if ARGS.mode=='audit': result=audit(env,ad,algo)
        elif ARGS.mode=='architecture': result=base.architecture_smoke(env,ad,algo)
        elif ARGS.mode=='train': result=train(env,ad,algo)
        else: result=base.deterministic_rollout(env,ad,algo,100,ARGS.phase,ARGS.run_root/'eval.csv')
        print('S1W_WORKER='+result['status'],flush=True); return 0 if result['status'] in ('PASS','COMPLETE') else 2
    except BaseException as e:
        dump(ARGS.run_root/'s1w_worker_failure.json',{'exception_type':type(e).__name__,'exception':repr(e),'traceback':traceback.format_exc()}); raise
    finally:
        if env is not None: env.close()
        base.s1.simulation_app.close()
if __name__=='__main__': raise SystemExit(main())
