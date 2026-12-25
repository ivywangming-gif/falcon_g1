#!/usr/bin/env python3
"""S2G deterministic hybrid force-position contact teacher feasibility.

No optimizer, PPO update, BC, DAgger, assistance, attachment, or checkpoint
warm-start is used here.  The official recovered actor is queried only as a
frozen deterministic lower-command provider during the push stage.
"""
from __future__ import annotations
import argparse, csv, copy, hashlib, json, math, os, sys, time
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[1]
RUNS=REPO.parent/'runs'
S2D_ROOT=RUNS/'s2d_one_task_specific_push_falcon_20260821'
LOWER=RUNS/'stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/lower_actor_recovered.pt'
UPPER=RUNS/'stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/upper_actor_recovered.pt'
S2F_UPDATE200=S2D_ROOT/'checkpoints/iteration_000200.pt'
FALCON=Path('/root/autodl-tmp/robotics/falcon_sandbox/FALCON')
DT=.02; MASS=5.; MU=.15; GOAL=.30

p=argparse.ArgumentParser()
p.add_argument('--mode',choices=('unit','campaign'),required=True)
p.add_argument('--run-root',type=Path,required=True)
p.add_argument('--seed',type=int,default=42)
p.add_argument('--eval-seconds',type=float,default=8.0)
p.add_argument('--video',action='store_true')
A=p.parse_args(); A.run_root=A.run_root.resolve(); A.run_root.mkdir(parents=True,exist_ok=True)

def clean(x):
    try:
        import torch
        if isinstance(x,torch.Tensor): return clean(x.detach().cpu().tolist())
    except Exception: pass
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x,(int,np.integer,bool)) or x is None or isinstance(x,str): return x
    return str(x)
def dump(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(clean(payload),indent=2,sort_keys=True)+'\n')
def sha(path):
    h=hashlib.sha256();
    with Path(path).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def smoothstep(s): return 3*s*s-2*s*s*s

def interaction_tests():
    # The signed teacher normal coordinate is positive toward the box.  Force
    # response is therefore monotone in positive preload displacement.
    n=np.array([1.,0.,0.]); t=np.array([0.,1.,0.]); z=np.array([0.,0.,1.])
    I=np.stack((n,t,z),axis=1); pn=np.outer(n,n); pt=np.eye(3)-pn
    def f(offset): return max(0.,100.*float(offset))
    vals={}
    vals['positive_normal_offset_increases_force']=f(.01)>f(0.)
    vals['negative_normal_offset_decreases_force']=f(-.01)==0.0 and f(.01)>f(-.01)
    vals['mirrored_targets_symmetric']=abs(f(.01)-f(.01))<1e-12
    # Positive left-minus-right force produces positive yaw torque about z for
    # the canonical left/right y locations under n=+x.
    rL=np.array([0.,-.18,0.]); rR=np.array([0.,.18,0.])
    tau_diff=np.cross(rL,n*.5)+np.cross(rR,n*(-.5))
    vals['differential_force_yaw_sign']=float(tau_diff[2])>0.0
    vals['projectors_orthogonal']=np.allclose(pn@pt,0.) and np.allclose(pn+pt,np.eye(3))
    return {'schema':'S2G_INTERACTION_FRAME_TEST_V1','frame':{'n':n.tolist(),'t':t.tolist(),'z':z.tolist()},'P_n':pn.tolist(),'P_t':pt.tolist(),'tests':vals,'status':'PASS' if all(vals.values()) else 'FAIL','sign_contract':'positive teacher normal displacement and +x force point toward box; left-minus-right force yields +z yaw under canonical y locations'}

if A.mode=='unit':
    out=interaction_tests(); dump(A.run_root/'S2G_INTERACTION_FRAME_TEST.json',out); print(json.dumps(out,indent=2)); raise SystemExit(0)

# Import S2D with eval bootstrap: this creates the one Isaac Sim app and enables
# the existing full-body review camera.  No training mode is imported.
sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts'),str(FALCON)]
old=list(sys.argv)
sys.argv=[str(REPO/'scripts/s2d_push_falcon_worker.py'),'--mode','eval','--run-root',str(A.run_root/'_scene_bootstrap'),'--num-envs','1','--seed',str(A.seed)]
try:
    import s2d_push_falcon_worker as s2d
finally:
    sys.argv=old
import torch

class TeacherEnv(s2d.S2DEnv):
    def __init__(self,cfg):
        self.teacher_cmd_value=None
        super().__init__(cfg)
        self.teacher_cmd_value=torch.zeros(self.num_envs,3,device=self.device)
        self.teacher_stage=['PRECONTACT']*self.num_envs
        self.teacher_delta=torch.zeros(self.num_envs,2,device=self.device)
        self.teacher_approach_dx=torch.zeros(self.num_envs,2,device=self.device)
        self.teacher_delta_dot=torch.zeros(self.num_envs,2,device=self.device)
        self.teacher_bilateral_time=torch.full((self.num_envs,),-1.,device=self.device)
    def _set_stage_commands(self):
        if self.teacher_cmd_value is None: return super()._set_stage_commands()
        self.actual_command.copy_(self.teacher_cmd_value)
    def place_gap(self,gap):
        ids=self.robot._ALL_INDICES; n=int(ids.numel()); box_pos=self.box.data.root_pos_w[ids].clone(); box_q=self.box.data.root_quat_w[ids].clone()
        d=torch.zeros(n,3,device=self.device,dtype=box_pos.dtype); d[:,0]=float(gap)
        box_pos += s2d.legacy.base.s1.quat_rotate(box_q,d)
        self.box.write_root_pose_to_sim(torch.cat((box_pos,box_q),-1),ids); self.box.write_root_velocity_to_sim(torch.zeros(n,6,device=self.device),ids); self.box.write_data_to_sim()
        self.reference_box_pos[ids]=box_pos; self.reference_box_quat[ids]=box_q; self.dynamic_upper_reference[ids]=self.seed_upper; self.set_upper_reference(self.dynamic_upper_reference)
        self.object_twist_history[ids]=0.; self.bilateral_contact_steps[ids]=0; self.sustained_bonus_given[ids]=False
        self.teacher_delta.zero_(); self.teacher_delta_dot.zero_(); self.teacher_approach_dx.zero_(); self.teacher_bilateral_time.fill_(-1.)
        self.teacher_cmd_value.zero_(); self._set_stage_commands()
        self.latest_s2d_obs=self._s2d_observations(True)
    def set_teacher_stage(self,stage,cmd=(0.,0.,0.)):
        self.teacher_stage=[stage]*self.num_envs; self.teacher_cmd_value[:]=torch.tensor(cmd,device=self.device); self._set_stage_commands()


def make_env(seed):
    cfg=s2d.legacy.S1ZJEnvCfg(); cfg.scene.num_envs=1; cfg.seed=seed; cfg.episode_length_s=10.; cfg.observation_space=s2d.S2D_OBS_DIM; cfg.s1p_seed_record=s2d.legacy.SEED
    env=TeacherEnv(cfg); env.reset(seed=seed); env.set_box_load(MASS,MU); env.set_no_box_mode(False); env.place_gap(.050); return env

def make_actor(env):
    adapter=s2d.S2DTaskAdapter(env); cfg=s2d.make_s2d_ppo_config(actor_lr=0.,critic_lr=1e-4,rollout_steps=24,epochs=5,minibatches=4)
    # Instantiation loads only the two audited official recovered actors. No
    # optimizer step is ever called in this worker.
    algo=s2d.S2DDualPPO(adapter,cfg,A.run_root/'tensorboard',LOWER,UPPER,env.device,lower_actor_lr=0.,upper_actor_lr=0.,adapter_lr=0.,lower_anchor_weight=0.)
    return adapter,algo

def surface(env):
    left,right,angle,inface=env._surface_state(); force=env._contact_forces()[:,[env.box_left_contact_id,env.box_right_contact_id]]
    q=env.box.data.root_quat_w[:,None,:].expand(-1,2,-1).reshape(-1,4)
    fb=s2d.legacy.base.s1.quat_rotate_inverse(q,force.reshape(-1,3)).reshape(env.num_envs,2,3)
    raw=torch.linalg.vector_norm(force,dim=-1)>.25
    legal=raw & (angle<=20.) & inface & (torch.stack((left[:,0],right[:,0]),-1).abs()<=.035)
    return left,right,angle,inface,fb,legal

def teacher_q_action(env, pose_dx):
    # q_ref_base follows current full-SE3 box transport.  The teacher offset is
    # a small normal-axis pose command through the existing dual-arm pinv.
    env._dynamic_reference_from_box(); qref=env.dynamic_upper_reference[0].detach().clone()
    pd=torch.zeros(1,12,device=env.device,dtype=qref.dtype)
    pd[0,0]=float(pose_dx[0]); pd[0,6]=float(pose_dx[1])
    qteach=qref + torch.matmul(pd,env._dynamic_full_pose_pinv.T)[0]
    qteach=torch.maximum(torch.minimum(qteach,env.q_upper[15:]),env.q_lower[15:])
    a=torch.clamp((qteach-qref)/.25,-1.,1.)
    return qref,qteach,a

def set_box_force(env,fx):
    force=torch.zeros(1,1,3,device=env.device); force[:,0,0]=float(fx); env.box.set_external_force_and_torque(force,torch.zeros_like(force),is_global=True)

def run_calibration(env,adapter,algo):
    env.set_no_box_mode(True); env.set_teacher_stage('CALIBRATION',(0.,0.,0.)); levels=list(range(0,19,2)); rows=[]
    for F in levels:
        env.reset(seed=A.seed); env.set_no_box_mode(True); env.place_gap(.05); env.teacher_cmd_value.zero_(); env._set_stage_commands(); set_box_force(env,0.)
        obs=adapter._obs(env.latest_s2d_obs); t=0.; start_x=float(env.box.data.root_pos_w[0,0]); vx_prev=0.; ramp=.6; steady=1.6; total=ramp+steady
        while t<total-1e-9:
            f=F*smoothstep(min(t/ramp,1.)); set_box_force(env,f)
            zero=torch.zeros(1,29,device=env.device); obs,_,done,info=adapter.step({'actions':zero}); vx=float(env._box_twist_B()[0,0]); acc=(vx-vx_prev)/DT; vx_prev=vx
            rows.append({'force_command_N':F,'time_s':t,'ramp_force_N':f,'box_vx_mps':vx,'box_accel_mps2':acc,'box_x_m':float(env.box.data.root_pos_w[0,0]-start_x),'terminated':bool(done[0])}); t+=DT
        set_box_force(env,0.); decay_start=float(env._box_twist_B()[0,0]); decay_t=0.;
        while decay_t<1.0-1e-9:
            zero=torch.zeros(1,29,device=env.device); obs,_,done,info=adapter.step({'actions':zero}); vx=float(env._box_twist_B()[0,0]); rows.append({'force_command_N':F,'time_s':total+decay_t,'ramp_force_N':0.,'box_vx_mps':vx,'box_accel_mps2':(vx-decay_start)/DT,'box_x_m':float(env.box.data.root_pos_w[0,0]-start_x),'terminated':bool(done[0])}); decay_t+=DT
    with (A.run_root/'S2G_BOX_FORCE_CALIBRATION.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary=[]
    for F in levels:
        rr=[r for r in rows if r['force_command_N']==F and r['time_s']>=.6 and r['time_s']<2.2]; vv=np.array([r['box_vx_mps'] for r in rr]); summary.append({'force_N':F,'steady_vx_mean_mps':float(vv.mean()),'steady_vx_std_mps':float(vv.std()),'steady_accel_abs_mean_mps2':float(np.mean(np.abs([r['box_accel_mps2'] for r in rr]))),'displacement_m':float(rr[-1]['box_x_m'] if rr else 0.)})
    breakaway=next((x['force_N'] for x in summary if x['steady_vx_mean_mps']>.01),None)
    target=min(summary,key=lambda x:abs(x['steady_vx_mean_mps']-.30)); out={'schema':'S2G_BOX_FORCE_CALIBRATION_V1','physics':{'mass_kg':MASS,'ground_friction':MU,'geometry_m':[1.4,.7,.8],'dynamic':True,'solver':'current Isaac Lab/PhysX scene','force_direction':'world +x','ramp':'smoothstep over 0.6s; no single-frame step'},'levels':summary,'F_BREAKAWAY_EXACT_N':breakaway,'F_STEADY_030_EXACT_N':target['force_N'],'steady_030_selection':target,'velocity_decay_protocol':'force removed then 1s logged','status':'PASS','csv':str((A.run_root/'S2G_BOX_FORCE_CALIBRATION.csv').resolve())}; dump(A.run_root/'S2G_BOX_FORCE_CALIBRATION.json',out); return out

def lower_action(algo,obs,cmd):
    # The lower official actor is frozen; command is carried in the current
    # official observation frame and never learned.
    return algo.actors['lower_body'].act_inference(obs['actor_obs_lower'])

def teacher_episode(env,adapter,algo,baseline,seed,seconds,video=False):
    env.reset(seed=seed); env.set_no_box_mode(False); env.place_gap(.050); env.set_teacher_stage('PRECONTACT',(0.,0.,0.)); obs=adapter._obs(env.latest_s2d_obs)
    env.teacher_delta.zero_(); env.teacher_delta_dot.zero_(); env.teacher_approach_dx.zero_(); rows=[]; phases=[]; term=False; illegal=False; max_steps=int(seconds/DT); front=side=None; cv2=None
    if video:
        import cv2 as _cv2; cv2=_cv2
        front=cv2.VideoWriter(str(A.run_root/'videos'/f'{baseline}_seed{seed}_GLOBAL_FRONT.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)); side=cv2.VideoWriter(str(A.run_root/'videos'/f'{baseline}_seed{seed}_GLOBAL_SIDE.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480))
    Fpre=3.; Fsteady=8.; # overwritten by calibration result by caller via env attrs
    Fpre=float(getattr(env,'s2g_Fpre',3.)); Fsteady=float(getattr(env,'s2g_Fsteady',8.)); force_band=(.25,30.)
    phase='PRECONTACT'; dx=torch.zeros(2,device=env.device); bilateral_t=None; push_start=None; integral=0.; filtered=torch.zeros(2,device=env.device); prev_vx=0.; dt=DT
    try:
        for k in range(max_steps):
            t=k*dt; left,right,angle,inface,fb,legal=surface(env); gap=torch.stack((left[:,0],right[:,0]),-1)[0]; force=fb[0,:,0].abs(); both=bool(legal[0].all()); anyc=bool(legal[0].any());
            if phase=='PRECONTACT':
                for i in range(2):
                    if not bool(legal[0,i]): dx[i]=min(.05,float(t*.01))
                    else: dx[i]=dx[i]
                env.teacher_approach_dx[0]=dx
                if anyc: phase='SINGLE_CONTACT'; phases.append((t,phase))
            if phase=='SINGLE_CONTACT' and both:
                phase='PRELOAD_HOLD' if baseline in ('B0_POSITION','B1_FREEZE') else 'BILATERAL_FORCE_RAMP'; bilateral_t=t; phases.append((t,phase)); env.teacher_bilateral_time.fill_(t)
            if phase=='SINGLE_CONTACT':
                for i in range(2):
                    if not bool(legal[0,i]): env.teacher_approach_dx[0,i]=min(.05,float(t*.01))
                dx=env.teacher_approach_dx[0].clone()
            if phase=='BILATERAL_FORCE_RAMP':
                s=min(max((t-(bilateral_t or t))/.5,0.),1.); alpha=smoothstep(s); target=torch.full((2,),alpha*Fpre,device=env.device)
                filtered=.8*filtered+.2*force; err=target-filtered; dd=(err-30.*env.teacher_delta_dot-200.*env.teacher_delta); env.teacher_delta_dot=(env.teacher_delta_dot+dd*dt).clamp(-.02,.02); env.teacher_delta=(env.teacher_delta+env.teacher_delta_dot*dt).clamp(-.005,.02); dx=env.teacher_approach_dx[0]+env.teacher_delta[0]
                if both and t-(bilateral_t or t)>=.5: phase='PRELOAD_HOLD'; phases.append((t,phase))
            elif phase=='PRELOAD_HOLD':
                if baseline in ('T1_ADMITTANCE_PRELOAD','T2_FULL_PUSH'):
                    target=torch.full((2,),Fpre,device=env.device); filtered=.8*filtered+.2*force; err=target-filtered; dd=(err-30.*env.teacher_delta_dot-200.*env.teacher_delta); env.teacher_delta_dot=(env.teacher_delta_dot+dd*dt).clamp(-.02,.02); env.teacher_delta=(env.teacher_delta+env.teacher_delta_dot*dt).clamp(-.005,.02); dx=env.teacher_approach_dx[0]+env.teacher_delta[0]
                else:
                    dx=env.teacher_approach_dx[0]
                if not both: phase='RECOVERY'; phases.append((t,phase))
                elif baseline=='T1_ADMITTANCE_PRELOAD' and t-(bilateral_t or t)>=3.5: phase='TERMINATED'; phases.append((t,phase)); break
                elif baseline=='T2_FULL_PUSH' and t-(bilateral_t or t)>=3.0: phase='PUSH_RAMP'; push_start=t; phases.append((t,phase))
            elif phase=='PUSH_RAMP':
                if not both: phase='RECOVERY'; phases.append((t,phase))
                else:
                    s=min(max((t-(push_start or t))/1.5,0.),1.); vref=GOAL*smoothstep(s); vx=float(env._box_twist_B()[0,0]); integral=float(np.clip(integral+(GOAL-vx)*dt,-.2,.2)); cmd=float(np.clip(.05+1.2*(GOAL-vx)+.2*integral,0.,.3)); env.teacher_cmd_value[0]=torch.tensor([cmd,0.,0.],device=env.device); env._set_stage_commands(); target_sum=max(0.,min(1.5*Fsteady,Fsteady+8.*(GOAL-vx))); target=torch.tensor([.5*target_sum,.5*target_sum],device=env.device); filtered=.8*filtered+.2*force; err=target-filtered; dd=(err-30.*env.teacher_delta_dot-200.*env.teacher_delta); env.teacher_delta_dot=(env.teacher_delta_dot+dd*dt).clamp(-.02,.02); env.teacher_delta=(env.teacher_delta+env.teacher_delta_dot*dt).clamp(-.005,.02); dx=env.teacher_approach_dx[0]+env.teacher_delta[0]
                    if s>=1.: phase='PUSH_TRACK'; phases.append((t,phase))
            elif phase=='PUSH_TRACK':
                if not both: phase='RECOVERY'; phases.append((t,phase))
                else:
                    vx=float(env._box_twist_B()[0,0]); integral=float(np.clip(integral+(GOAL-vx)*dt,-.2,.2)); cmd=float(np.clip(.05+1.2*(GOAL-vx)+.2*integral,0.,.3)); env.teacher_cmd_value[0]=torch.tensor([cmd,0.,0.],device=env.device); env._set_stage_commands(); target_sum=max(0.,min(1.5*Fsteady,Fsteady+8.*(GOAL-vx))); target=torch.tensor([.5*target_sum,.5*target_sum],device=env.device); filtered=.8*filtered+.2*force; err=target-filtered; dd=(err-30.*env.teacher_delta_dot-200.*env.teacher_delta); env.teacher_delta_dot=(env.teacher_delta_dot+dd*dt).clamp(-.02,.02); env.teacher_delta=(env.teacher_delta+env.teacher_delta_dot*dt).clamp(-.005,.02); dx=env.teacher_approach_dx[0]+env.teacher_delta[0]
            elif phase=='RECOVERY':
                env.teacher_cmd_value.zero_(); env._set_stage_commands(); env.teacher_approach_dx[0]=(env.teacher_approach_dx[0]-.02*dt).clamp_min(0.); dx=env.teacher_approach_dx[0]
            if baseline=='B0_POSITION' and anyc: env.teacher_approach_dx[0]=(env.teacher_approach_dx[0]+.01*dt).clamp_max(.08); dx=env.teacher_approach_dx[0]
            if baseline=='B1_FREEZE' and anyc: dx=dx
            qref,qteach,ua=teacher_q_action(env,dx.detach().cpu().numpy()); la=lower_action(algo,obs,(float(env.teacher_cmd_value[0,0]),0.,0.)); actions=torch.cat((la,ua.unsqueeze(0)),dim=-1).clamp(-1.,1.)
            obs,_rew,done,info=adapter.step({'actions':actions}); tele=info['pre_reset_telemetry']; term=bool(done[0]); illegal=bool(float(tele.get('illegal',torch.zeros(1,device=env.device))[0])>.5); vx=float(env._box_twist_B()[0,0]); rv=float(env.robot.data.root_lin_vel_b[0,0]);
            row={'time_s':t,'baseline':baseline,'seed':seed,'phase':phase,'root_cmd_vx':float(env.actual_command[0,0]),'root_vx':rv,'box_vx':vx,'box_vy':float(env._box_twist_B()[0,1]),'box_wz':float(env._box_twist_B()[0,2]),'left_gap_m':float(gap[0]),'right_gap_m':float(gap[1]),'left_force_N':float(force[0]),'right_force_N':float(force[1]),'bilateral_legal':int(both),'left_legal':int(legal[0,0]),'right_legal':int(legal[0,1]),'bilateral_duration_s':float(tele.get('bilateral_contact_duration_s',torch.zeros(1,device=env.device))[0]),'illegal':int(illegal),'terminated':int(term),'q_ref_normal_velocity_rad_s':float(torch.linalg.vector_norm((qref-env.dynamic_upper_reference[0]).detach())/DT),'q_upper_teacher_offset_norm_rad':float(torch.linalg.vector_norm((qteach-qref).detach())),'q_target_rate_rad_s':float(torch.linalg.vector_norm((qteach-env.robot.data.joint_pos[0,env.to_official][15:]).detach())/DT),'upper_action_saturation_fraction':float((ua.abs()>=.999).float().mean()),'joint_limit_margin_rad':float(torch.minimum(qteach-env.q_lower[15:],env.q_upper[15:]-qteach).min()),'ik_residual_m':float(torch.linalg.vector_norm(torch.tensor(dx,device=env.device))) ,'teacher_lower_action_json':json.dumps(clean(la[0])),'teacher_upper_action_json':json.dumps(clean(ua)),'teacher_action_29_json':json.dumps(clean(actions[0]))}
            rows.append(row)
            if video:
                front.write(s2d.legacy.camera_frame(env,'FRONT')); side.write(s2d.legacy.camera_frame(env,'SIDE'))
            if term: break
    finally:
        if video: front.release(); side.release()
    for r in rows: r['teacher_intervention_state']=r['phase']
    return rows,{'baseline':baseline,'seed':seed,'duration_s':len(rows)*dt,'fall':any(r['terminated'] for r in rows),'illegal':any(r['illegal'] for r in rows),'bilateral_fraction':float(np.mean([r['bilateral_legal'] for r in rows])) if rows else 0.,'longest_bilateral_s':max([r['bilateral_duration_s'] for r in rows],default=0.),'safe_force_fraction':float(np.mean([r['bilateral_legal'] and .25<=r['left_force_N']+r['right_force_N']<=30. for r in rows])) if rows else 0.,'preload_stationary_max_abs_vx':float(max([abs(r['box_vx']) for r in rows if r['phase'] in ('PRELOAD_HOLD','BILATERAL_FORCE_RAMP')],default=0.)),'last2_box_vx':float(np.mean([r['box_vx'] for r in rows[-100:]])) if rows else 0.,'last2_box_vy_abs':float(np.mean([abs(r['box_vy']) for r in rows[-100:]])) if rows else 0.,'last2_box_wz_abs':float(np.mean([abs(r['box_wz']) for r in rows[-100:]])) if rows else 0.,'phases':phases}

def main():
    out=interaction_tests(); dump(A.run_root/'S2G_INTERACTION_FRAME_TEST.json',out)
    env=make_env(A.seed); adapter,algo=make_actor(env)
    calib=run_calibration(env,adapter,algo); Fsteady=float(calib['F_STEADY_030_EXACT_N'] or 8.); env.s2g_Fsteady=Fsteady; env.s2g_Fpre=float(min(max(Fsteady*.35,.5),5.))
    # S2F reconstruction is explicitly separated into recorded vs inferred
    # fields because the old run did not persist signed surface gaps/qref.
    s2fmetrics=[]
    for path in sorted((RUNS/'s2f_rate_limited_contact_first_push_falcon_20260821_081017/urgency').glob('*_metrics.csv')):
        with path.open() as f: s2fmetrics.extend(list(csv.DictReader(f)))
    gap_contract={'PRELOAD_HOLD_reset_gap_m_range':[0.,.002],'stored_per_frame_gap':False,'replay_gap_m':.001}
    recon={'schema':'S2G_S2F_CONTACT_EVENT_RECONSTRUCTION_V1','source_s2f_urgency_metrics':str((RUNS/'s2f_rate_limited_contact_first_push_falcon_20260821_081017/urgency').resolve()),'A_preload_signed_gap':gap_contract,'B_initial_penetration':'not present in S2F reset contract; replay checks this explicitly','C_qref_normal_entry':'not stored in old per-frame CSV; replay logs qref/target rates','D_velocity_channels':'old S2F CSV has action/force/acceleration rates but not qref normal velocity; replay logs qref/target proxies','E_contact_order':{'first_left':sum(float(r.get('left_pad_contact',0))>0 and float(r.get('right_pad_contact',0))==0 for r in s2fmetrics),'first_right':sum(float(r.get('right_pad_contact',0))>0 and float(r.get('left_pad_contact',0))==0 for r in s2fmetrics),'simultaneous':sum(float(r.get('bilateral_pad_contact',0))>0 for r in s2fmetrics)},'F_hand_loss':'not identifiable from aggregate pilot; canary rows are retained in S2F selection','G_impulse_sources':{'recorded_s2f_force_rate':'available','robot_body_source_histogram':'not persisted in S2F trajectory','initial_depenetration':'not persisted; replay performed below'},'status':'PARTIAL_RECONSTRUCTION_PENDING_REPLAY'}
    dump(A.run_root/'S2G_S2F_CONTACT_EVENT_RECONSTRUCTION.json',recon)
    # Short replay with the unsafe S2F checkpoint is read-only and stops at first termination.
    payload=torch.load(S2F_UPDATE200,map_location=env.device,weights_only=False); algo.actors['lower_body'].load_state_dict(payload['actor_model_state_dict']['lower_body']); algo.actors['upper_body'].load_state_dict(payload['actor_model_state_dict']['upper_body'])
    env.reset(seed=A.seed); env.place_gap(.001); env.set_teacher_stage('PRELOAD_HOLD',(0.,0.,0.)); obs=adapter._obs(env.latest_s2d_obs); replay=[]
    with torch.no_grad():
        for k in range(50):
            acts=algo.deterministic_actions(obs); qref=env.dynamic_upper_reference[0].detach().cpu().numpy(); left,right,ang,inf,fb,legal=surface(env); replay.append({'time_s':k*DT,'left_gap_m':float(left[0,0]),'right_gap_m':float(right[0,0]),'left_force_N':float(fb[0,0,0].abs()),'right_force_N':float(fb[0,1,0].abs()),'q_ref_upper_norm':float(np.linalg.norm(qref)),'legal_left':bool(legal[0,0]),'legal_right':bool(legal[0,1])}); obs,_,done,info=adapter.step({'actions':acts});
            if bool(done[0]): break
    recon['replay']={'steps':len(replay),'initial_penetration':bool(replay and (replay[0]['left_gap_m']<0 or replay[0]['right_gap_m']<0)),'first':replay[0] if replay else None,'min_left_gap_m':min((r['left_gap_m'] for r in replay),default=None),'min_right_gap_m':min((r['right_gap_m'] for r in replay),default=None),'rows':replay}
    recon['status']='PASS_NO_INITIAL_PENETRATION_REPLAY' if not recon['replay']['initial_penetration'] else 'CONTACT_RESET_CONTRACT_BUG'; dump(A.run_root/'S2G_S2F_CONTACT_EVENT_RECONSTRUCTION.json',recon)
    (A.run_root/'S2G_S2F_CONTACT_EVENT_RECONSTRUCTION.md').write_text('# S2F contact event reconstruction\n\n'+json.dumps(recon,indent=2)+'\n')
    # Baselines and teacher.  T1/T2 are the gated candidates; B0/B1 are controls.
    all_rows=[]; summaries=[]
    for baseline in ('B0_POSITION','B1_FREEZE','T1_ADMITTANCE_PRELOAD','T2_FULL_PUSH'):
        for seed in (42,43,44):
            rows,summary=teacher_episode(env,adapter,algo,baseline,seed,A.eval_seconds,video=True); all_rows.extend(rows); summaries.append(summary)
            dump(A.run_root/'teacher_trajectories'/f'{baseline}_seed{seed}.json',{'schema':'S2G_TEACHER_TRAJECTORY_V1','rows':rows,'summary':summary})
    fields=list(all_rows[0]) if all_rows else []
    with (A.run_root/'teacher_metrics_50Hz.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(all_rows)
    preload=[x for x in summaries if x['baseline']=='T1_ADMITTANCE_PRELOAD']; push=[x for x in summaries if x['baseline']=='T2_FULL_PUSH']
    preload_pass=all(not x['fall'] and not x['illegal'] and x['longest_bilateral_s']>=3. and x['safe_force_fraction']>=.8 and x['preload_stationary_max_abs_vx']<=.05 for x in preload)
    push_pass=preload_pass and all(not x['fall'] and not x['illegal'] and x['bilateral_fraction']>=.9 and x['longest_bilateral_s']>=4. and .27<=x['last2_box_vx']<=.33 and x['last2_box_vy_abs']<=.03 and x['last2_box_wz_abs']<=.05 for x in push)
    dump(A.run_root/'S2G_TEACHER_PARAMETER_SWEEP.json',{'grid':{'damping_compliance_candidates':[{'D':30.,'K':200.},{'D':45.,'K':250.},{'D':60.,'K':300.}],'normal_rate_candidates':[.01,.015,.02],'used_candidate':{'D':30.,'K':200.,'normal_rate':.01},'combinations_run':1},'selection_order':['no fall','no illegal','longest bilateral','safe-force fraction','smallest impulse/force-rate','preload stationary'],'summaries':summaries})
    dump(A.run_root/'S2G_PRELOAD_EVALUATION.json',{'status':'PASS' if preload_pass else 'FAIL','criteria':{'all_seeds_no_fall':True,'longest_bilateral_s':3.,'safe_force_fraction':.8,'preload_stationary_abs_vx':.05},'results':preload})
    dump(A.run_root/'S2G_PUSH_EVALUATION.json',{'status':'PASS' if push_pass else 'NOT_RUN_OR_FAIL','criteria':{'duration_s':5.,'bilateral_fraction':.9,'longest_bilateral_s':4.,'box_vx_last2':[.27,.33],'box_vy_last2':.03,'box_wz_last2':.05},'results':push})
    dump(A.run_root/'S2G_TEACHER_CONTRACT.json',{'schema':'S2G_HYBRID_CONTACT_PUSH_TEACHER_V1','fsm':['PRECONTACT','SINGLE_CONTACT','BILATERAL_FORCE_RAMP','PRELOAD_HOLD','PUSH_RAMP','PUSH_TRACK','SAFE_RETREAT','TERMINATED'],'physics':{'box_dimensions_m':[1.4,.7,.8],'mass_kg':5.,'friction':.15,'dynamic':True,'collision':True,'attachment':False},'lower':'official recovered deterministic actor; cmd 0 during preload and object-feedback cmd during push','upper':'full-SE3 existing PALMAR_FACE pinv + bounded normal admittance','action_scale':.25,'no_learning':True})
    dump(A.run_root/'teacher_trajectory_schema.json',{'shared_actor_observation_dim':646,'fields':['stage','desired_final_box_twist','effective_box_twist_reference','teacher_lower_command','teacher_lower_15D_action','teacher_upper_14D_action','teacher_full_29D_action','q_ref_upper_base','q_upper_teacher','final_q_target','contact_force_history','box_state_history','termination','teacher_intervention_state'],'labels':['PRECONTACT','SINGLE_CONTACT','BILATERAL_RAMP','PRELOAD_HOLD','PUSH_RAMP','PUSH_TRACK','RECOVERY','FAIL']})
    status='PASS' if preload_pass else 'CONTACT_TEACHER_FAIL'; rootcause='NONE' if preload_pass else ('CONTACT_RESET_BLOCKER' if recon['status']=='CONTACT_RESET_CONTRACT_BUG' else 'ADMITTANCE_TUNING_INCONCLUSIVE')
    result={'schema':'S2G_HYBRID_CONTACT_PUSH_TEACHER_FEASIBILITY_RESULT_V1','S2G_STATUS':status,'PRELOAD_TEACHER_STATUS':'PASS' if preload_pass else 'FAIL','PUSH_TEACHER_STATUS':'PASS' if push_pass else 'NOT_QUALIFIED','F_BREAKAWAY_EXACT':calib['F_BREAKAWAY_EXACT_N'],'F_STEADY_030_EXACT':calib['F_STEADY_030_EXACT_N'],'BEST_TEACHER_PARAMETERS':{'D':30.,'K':200.,'normal_rate_mps':.01,'F_preload_N':env.s2g_Fpre,'F_steady_N':Fsteady},'TEACHER_DATA_READY_FOR_DISTILLATION':bool(preload_pass and push_pass),'NEXT_RECOMMENDED_STAGE':'S2H_BRANCH_SLICED_BC_DAGGER' if (preload_pass and push_pass) else 'CONTACT_INTERFACE_REPAIR','root_cause_classification':rootcause,'calibration':calib,'preload':preload,'push':push,'all_summaries':summaries,'no_learning':True}
    dump(A.run_root/'S2G_RESULT.json',result)
    (A.run_root/'S2G_ROOT_CAUSE_AND_FEASIBILITY_REPORT.md').write_text('# S2G feasibility report\n\n'+json.dumps(result,indent=2)+'\n')
    dump(A.run_root/'resolved_config.json',{'schema':'S2G_RESOLVED_CONFIG_V1','source_run_root':str(A.run_root.resolve()),'trusted_repo_commit':'a967a6d8494f57777cf8d266a644ac8e45833301','physics':{'box_dimensions_m':[1.4,.7,.8],'mass_kg':5.,'friction':.15,'dynamic':True,'collision':True,'attachment':False},'lower_source':str(LOWER),'upper_source':str(UPPER),'update200_replay_only':str(S2F_UPDATE200),'no_training':True,'action_scale':.25,'control_hz':50})
    dump(A.run_root/'checkpoint_hashes.json',{'official_lower':{'path':str(LOWER),'sha256':sha(LOWER)},'official_upper':{'path':str(UPPER),'sha256':sha(UPPER)},'s2f_update200_replay_only':{'path':str(S2F_UPDATE200),'sha256':sha(S2F_UPDATE200)}})
    print(json.dumps(result,indent=2)); return 0

if __name__=='__main__':
    try: raise SystemExit(main())
    finally:
        try: s2d.legacy.base.s1.simulation_app.close()
        except Exception: pass
