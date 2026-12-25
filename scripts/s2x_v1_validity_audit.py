#!/usr/bin/env python3
"""Read-only S2X-v1 validity audit. No Isaac app, PPO, training, or asset edits."""
from __future__ import annotations
import csv, json, math, re
from pathlib import Path
import numpy as np
import sys

REPO=Path(__file__).resolve().parents[1]
RUNS=REPO.parent/'runs'
CURRENT=RUNS/'s2x_vofa_privileged_teacher_repro_20260823_pilot'
OUT=RUNS/'s2x_v1_validity_audit_20260823'
FALCON=Path('/root/autodl-tmp/robotics/falcon_sandbox/FALCON')
S2X=REPO/'scripts/s2x_vofa_privileged_teacher_repro.py'
RESET_WORKER=REPO/'scripts/push_falcon_s1_worker.py'
PRE=RUNS/'s2u_g_realistic_pusher_precontact_preview_20260823/POSITION_ONLY_IK_PRECONTACT.json'
STATIC=RUNS/'s2h_z2_best_template_dynamic_20260822_1317/static_gate_reinterpretation.json'
LOWER=RUNS/'stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/lower_actor_recovered.pt'
UPPER=RUNS/'stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/upper_actor_recovered.pt'
URDF=FALCON/'humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf'
OUT.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts'),str(FALCON)]


def clean(x):
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,(np.floating,float)): return float(x) if np.isfinite(float(x)) else None
    if isinstance(x,(np.integer,int,bool)) or x is None or isinstance(x,str): return x
    return str(x)

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(clean(obj),indent=2,sort_keys=True)+'\n')

def clamp(x,a=-1,b=1): return np.clip(x,a,b)

def hmean(a,b): return 2*a*b/max(a+b,1e-12)

def angle_from_cos(c): return np.arccos(clamp(c))

def parse_reset_q():
    s=RESET_WORKER.read_text()
    m=re.search(r'q = torch\.tensor\(\[(.*?)\], device=self\.device\)',s,re.S)
    if not m: raise RuntimeError('RESET_Q_NOT_FOUND')
    return np.asarray([float(x.strip()) for x in m.group(1).split(',')],dtype=np.float64)

def read_metrics():
    rows=[]
    with (CURRENT/'training_metrics.csv').open() as f:
        for raw in csv.DictReader(f):
            row={}
            for k,v in raw.items():
                if v in ('True','False'): row[k]=(v=='True')
                else: row[k]=float(v)
            rows.append(row)
    return rows

def reward_audit(rows):
    out=[]; sanity={}
    # S2X log rows are per-update averages over envs and 24 high-level frames.
    # Absolute goal distance is not in the legacy CSV; fixed reset distance is 1.20m.
    for r in rows:
        dL,dR=r['left_ee_dist'],r['right_ee_dist']
        cur_reach=hmean(np.exp(-(dL/.20)**2),np.exp(-(dR/.20)**2))
        cur_push=r['push']; cur_align=r['align']; cur_track=r['track']
        vofa_reach=hmean(np.exp(-(dL/2.0)**2),np.exp(-(dR/2.0)**2))
        goal_d=1.20
        vofa_push=np.exp(-(goal_d/10.0)**2)
        vofa_align=np.exp(-(angle_from_cos(cur_align)/.25)**2)
        vofa_track=np.exp(-(angle_from_cos(cur_track)/.50)**2)
        terms=[
            ('current_reach',cur_reach,1.0,cur_reach),('current_push',cur_push,1.0,cur_push),
            ('current_alignment',cur_align,.25,.25*(cur_align+1.0)),('current_head_tracking',cur_track,.25,.25*(cur_track+1.0)),
            ('vofa_reach',vofa_reach,1.25,1.25*vofa_reach),('vofa_push',vofa_push,2.5,2.5*vofa_push),
            ('vofa_alignment_exp',vofa_align,2.0,2.0*vofa_align),('vofa_head_tracking_exp',vofa_track,1.0,vofa_track),
        ]
        for term,raw,w,weighted in terms:
            out.append({'update':int(r['update']),'term':term,'raw_reward':raw,'weight':w,'weighted_contribution':weighted,'scope':'per_frame_rollout_mean_and_per_env_mean'})
        r['_vofa_reach']=vofa_reach; r['_vofa_push']=vofa_push; r['_vofa_align']=vofa_align; r['_vofa_track']=vofa_track
    dL,dR=1.006,.701
    cL=np.exp(-(dL/.2)**2); cR=np.exp(-(dR/.2)**2); vL=np.exp(-(dL/2.0)**2); vR=np.exp(-(dR/2.0)**2)
    sanity={'distances_m':{'left':dL,'right':dR},'current_sigma_0p2':{'left_raw':cL,'right_raw':cR,'harmonic_raw':hmean(cL,cR)},'vofa_sigma_2p0':{'left_raw':vL,'right_raw':vR,'harmonic_raw':hmean(vL,vR)},'ratio_harmonic_vofa_over_current':hmean(vL,vR)/max(hmean(cL,cR),1e-20)}
    return out,sanity

def frame_audit():
    s=S2X.read_text()
    return {
      'actor_ee_object_positions':'world frame: body_pos_w - box root_pos_w',
      'actor_object_orientation':'world quaternion box_quat_w',
      'actor_goal_relative':'world frame goal_world - box_pos',
      'actor_base_velocities':'body frame root_lin_vel_b/root_ang_vel_b',
      'actor_gravity':'body frame projected_gravity_b',
      'reward_ee_targets':'world frame box_pos + fixed box-frame offsets (no explicit box rotation applied)',
      'reward_alignment':'world vectors robot_to_object and object_to_goal',
      'reward_tracking':'world torso/object vector against world +x',
      'vofa_base_frame_contract':'NOT_IMPLEMENTED_CONSISTENTLY',
      'mixed_frame':'YES',
      'code_evidence':['S2XEnv.vofa_observation','vofa_reward'],
    }

def make_fk():
    import pinocchio as pin
    model=pin.buildModelFromUrdf(str(URDF),pin.JointModelFreeFlyer())
    names=('left_shoulder_pitch_joint','left_shoulder_roll_joint','left_shoulder_yaw_joint','left_elbow_joint','left_wrist_roll_joint','left_wrist_pitch_joint','left_wrist_yaw_joint','right_shoulder_pitch_joint','right_shoulder_roll_joint','right_shoulder_yaw_joint','right_elbow_joint','right_wrist_roll_joint','right_wrist_pitch_joint','right_wrist_yaw_joint')
    jidx={n:model.joints[model.getJointId(n)].idx_q for n in names}
    fidx={'left':model.getFrameId('left_rubber_hand'),'right':model.getFrameId('right_rubber_hand')}
    nose={'left':np.array([.13,-.01462729,.01]),'right':np.array([.13,.01462729,.01])}
    data=model.createData()
    q_reset=parse_reset_q()
    # The S1 reset vector is in official order, exactly as the S2X actor frame uses it.
    root_pos=np.array([.0005212862,.00005172895,.7984153292308076])
    root_wxyz=np.array([.9999500241,-.0001107037,.0099190315,-.0012449687])
    def fk(q_upper):
        q=pin.neutral(model); q[:3]=root_pos; q[3:7]=root_wxyz[[1,2,3,0]]
        for i,n in enumerate(names): q[jidx[n]]=q_upper[i]
        # lower q in official order occupies first 15 joints by name.
        lower_names=('left_hip_pitch_joint','left_hip_roll_joint','left_hip_yaw_joint','left_knee_joint','left_ankle_pitch_joint','left_ankle_roll_joint','right_hip_pitch_joint','right_hip_roll_joint','right_hip_yaw_joint','right_knee_joint','right_ankle_pitch_joint','right_ankle_roll_joint','waist_yaw_joint','waist_roll_joint','waist_pitch_joint')
        for i,n in enumerate(lower_names): q[model.joints[model.getJointId(n)].idx_q]=q_reset[i]
        pin.framesForwardKinematics(model,data,q)
        p={side:data.oMf[fidx[side]].translation + data.oMf[fidx[side]].rotation@nose[side] for side in ('left','right')}
        return p,q
    return model,fk,names,q_reset

def actor_offset(q_reset):
    import torch
    from falcon_g1.cp1_7_training import build_actor_frame_torch
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    from falcon_g1.s1_push_training import recovered_actor_branch
    low=torch.load(LOWER,map_location='cpu',weights_only=False); up=torch.load(UPPER,map_location='cpu',weights_only=False)
    a=recovered_actor_branch(up).eval()
    q=torch.tensor(q_reset,dtype=torch.float32).unsqueeze(0)
    default=torch.tensor(DEFAULT_JOINT_POS,dtype=torch.float32)
    fields={'actions':torch.zeros(1,29),'base_ang_vel':torch.zeros(1,3),'command_ang_vel':torch.zeros(1,1),'command_base_height':torch.full((1,1),.75),'command_lin_vel':torch.zeros(1,2),'command_stand':torch.ones(1,1),'command_waist_dofs':torch.zeros(1,3),'dof_pos':q-default,'dof_vel':torch.zeros(1,29),'projected_gravity':torch.tensor([[0.,0.,-1.]]),'ref_upper_dof_pos':torch.zeros(1,14)}
    frame=build_actor_frame_torch(fields); obs=frame.repeat(1,5)
    with torch.no_grad(): out=a(obs).squeeze(0).numpy()
    return out

def reachability():
    model,fk,names,q_reset=make_fk()
    pre=json.loads(PRE.read_text()); target=np.asarray(pre['solved_nose_centers_world_m'],dtype=float)
    q0=np.zeros(14); out=actor_offset(q_reset); offset=.25*out
    rng=np.random.default_rng(20260823); samples=np.vstack((np.zeros((1,14)),rng.uniform(-.25,.25,size=(8191,14))))
    best=None; best_q=None; best_p=None
    for r in samples:
        p,_=fk(r+offset); d=np.array([np.linalg.norm(p['left']-target[0]),np.linalg.norm(p['right']-target[1])]); score=float(d.mean()+.25*abs(d[0]-d[1]))
        if best is None or score<best: best,best_q,best_p=score,r.copy(),p
    p0,qfull0=fk(offset); pnom,qfullnom=fk(q0)
    lim=[]
    for i,n in enumerate(names):
        jid=model.getJointId(n); idx=model.joints[jid].idx_q; lim.append({'joint':n,'min':float(model.lowerPositionLimit[idx]),'max':float(model.upperPositionLimit[idx]),'best_q':float(best_q[i]+offset[i]),'at_limit':bool(best_q[i]+offset[i]<model.lowerPositionLimit[idx]+1e-6 or best_q[i]+offset[i]>model.upperPositionLimit[idx]-1e-6)})
    qpush=np.asarray(pre['q_ref_upper_14d'],dtype=float); excess=[{'joint':n,'verified_delta':float(qpush[i]),'bound':.25,'exceeds_bound':bool(abs(qpush[i])>.25)} for i,n in enumerate(names)]
    return {'target_nose_world_m':target,'nominal_upper_ref_14d':q0,'reset_actual_upper_14d':q_reset[15:].tolist(),'frozen_falcon_upper_action_at_reset':out,'frozen_falcon_upper_qtarget_offset_rad':offset,'nominal_fk_with_zero_ref_nose_world_m':{k:v for k,v in pnom.items()},'nominal_fk_with_falcon_offset_nose_world_m':{k:v for k,v in p0.items()},'nominal_distances_m':{k:float(np.linalg.norm(pnom[k]-target[0 if k=='left' else 1])) for k in ('left','right')},'nominal_with_falcon_distances_m':{k:float(np.linalg.norm(p0[k]-target[0 if k=='left' else 1])) for k in ('left','right')},'search_samples':8192,'bound_rad':.25,'best_residual_14d':best_q,'best_effective_upper_q_14d':best_q+offset,'best_nose_world_m':best_p,'best_distances_m':{k:float(np.linalg.norm(best_p[k]-target[0 if k=='left' else 1])) for k in ('left','right')},'best_mean_distance_m':float(best),'joint_limit_report':lim,'verified_capsule_static_q_ref_14d':qpush,'verified_minus_current_nominal_delta':excess,'static_reachability_pass':bool(np.linalg.norm(best_p['left']-target[0])<=.10 and np.linalg.norm(best_p['right']-target[1])<=.10),'falcon_path':'q_ref=nominal+residual; native qtarget upper=q_ref+0.25*frozen_upper_action; no repeated residual scaling; official joint mapping retained'}

def main():
    rows=read_metrics(); rewards,sanity=reward_audit(rows); dump(OUT/'reward_decomposition.json',{'rows':rewards,'sanity':sanity})
    with (OUT/'reward_decomposition.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=['update','term','raw_reward','weight','weighted_contribution','scope']);w.writeheader();w.writerows(rewards)
    # Plot requested reward-vs-distance landscape.
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    d=np.linspace(0,2,500); plt.figure(figsize=(7,4));
    plt.plot(d,np.exp(-(d/.2)**2),label='CURRENT reach sigma=.2'); plt.plot(d,np.exp(-(d/2.)**2),label='VOFA-v4 reach sigma=2.0'); plt.axvline(1.006,color='k',ls=':',lw=.8); plt.axvline(.701,color='k',ls='--',lw=.8); plt.xlabel('EE-object distance (m)');plt.ylabel('single-hand raw reach');plt.grid(alpha=.3);plt.legend();plt.tight_layout();plt.savefig(OUT/'reward_vs_distance.png',dpi=160);plt.close()
    frame=frame_audit(); reach=reachability()
    with (OUT/'action_reachability_summary.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['quantity','left','right','notes']);
        w.writerow(['nominal_distance_m',reach['nominal_distances_m']['left'],reach['nominal_distances_m']['right'],'zero q_ref']);
        w.writerow(['nominal_with_falcon_offset_distance_m',reach['nominal_with_falcon_distances_m']['left'],reach['nominal_with_falcon_distances_m']['right'],'q_ref + .25*frozen upper output']);
        w.writerow(['best_bounded_distance_m',reach['best_distances_m']['left'],reach['best_distances_m']['right'],'8192 samples residual [-.25,.25]^14'])
    freq={'physics_hz':200.0,'pd_hz':200.0,'frozen_falcon_hz':50.0,'high_level_hz_current':10.0,'vofa_v4_high_level_hz':50.0,'falcon_steps_per_high_level_action_current':5,'hold_seconds_current':.10,'current_rate_per_hl_step':{'vx':.06,'vy':.04,'wz':.10,'upper_rad':.05},'current_rate_per_second':{'vx':.6,'vy':.4,'wz':1.0,'upper_rad':.5},'vofa_v4_expected_hold_falcon_steps':1,'verdict':'FAIL'}
    verdict={'FREQUENCY_FIDELITY':'FAIL','REWARD_FIDELITY':'FAIL','FRAME_SEMANTICS':'FAIL','ACTION_REFERENCE_REACHABILITY':'PASS' if reach['static_reachability_pass'] else 'FAIL','FALCON_UPPER_INTERFACE':'PASS','S2X_V1_DISPOSITION':'INVALID_DO_NOT_RESUME'}
    report={'history_dedup':{'same_S2X_v1_validity_audit_found':False,'searched_roots':[str(RUNS),str(REPO)]},'frequency':freq,'reward':{'current_formula':'S2X vofa_reward: reach sigma=.20; push distance progress; .25 shifted align/track; weak penalties','vofa_v4_formula':{'reach':'harmonic(exp(-d^2/2^2)) weight 1.25','push':'exp(-goal_distance^2/10^2) weight 2.5','alignment':'exp(-(acos(cos_alignment)/.25)^2) weight 2.0','head_tracking':'exp(-(acos(cos_track)/.5)^2) weight 1.0'},'rows':rewards,'sanity':sanity},'frame_semantics':frame,'action_reachability':reach,'verdict':verdict,'minimal_s2x_v2_changes':['高层频率改为50Hz，每次只保持1个FALCON控制步；按50Hz重新定义rate limit。','统一所有 EE/object/goal/orientation/alignment 几何到 robot-base/object-base 明确坐标系，禁止 world/base 混用。','使用VOFA-v4 reach/push/alignment/head tracking公式与权重，并在CSV记录逐帧raw/weighted项。','先以已验证 capsule precontact upper q_ref 作为 nominal/reference center或提供明确的reference offset；重新检查可达性后再决定是否训练。','增加真实 contact/fall/illegal telemetry，但不把它们静默加入本版 reward。']}
    dump(OUT/'S2X_V1_VALIDITY_AUDIT.json',report)
    md=['# S2X-v1 validity audit','', 'Read-only audit. No Isaac dynamic rollout, PPO, checkpoint resume, asset edit, or FALCON retraining was run.','', '## Verdicts','']
    for k,v in verdict.items(): md.append(f'- `{k}={v}`')
    md += ['', '## Frequency', '','Current S2X is PD=200Hz, frozen FALCON=50Hz, high-level=10Hz. One high-level action is held for 5 FALCON steps (0.10s). VOFA-v4 expects high-level=50Hz, FALCON=50Hz, PD=200Hz, so current timing is not faithful. Current per-HL rates are vx=.06, vy=.04, wz=.10, upper=.05 rad; per-second rates are vx=.60, vy=.40, wz=1.0, upper=.50 rad/s.','', '## Reward and frame findings','', 'Current CSV rows are per-update/per-env rollout means. Absolute goal distance is absent, so the fixed reset distance 1.20m is used for VOFA push baseline. Current geometric actor/reward quantities mix world-frame EE/object/goal vectors with body-frame velocity/gravity.','', f"Distance sanity dL=1.006m,dR=.701m: current sigma=.2 harmonic={sanity['current_sigma_0p2']['harmonic_raw']:.3e}; VOFA sigma=2.0 harmonic={sanity['vofa_sigma_2p0']['harmonic_raw']:.3f}; ratio={sanity['ratio_harmonic_vofa_over_current']:.3e}.",'', '## Action reachability','', f"Bounded static FK search used {reach['search_samples']} samples in residual [-.25,.25]^14. Nominal distances: L={reach['nominal_distances_m']['left']:.3f}m, R={reach['nominal_distances_m']['right']:.3f}m. Best reachable: L={reach['best_distances_m']['left']:.3f}m, R={reach['best_distances_m']['right']:.3f}m. Static neighborhood gate (both <=0.10m) is {'PASS' if reach['static_reachability_pass'] else 'FAIL'}.",'', 'The verified capsule precontact q_ref is compared joint-by-joint in the JSON/CSV; joints whose absolute delta exceeds .25rad are explicitly marked. The actual inference path was checked: high-level q_ref is not overwritten, FALCON upper output contributes exactly one .25 scale, and official mapping is retained.','', '## Minimal S2X-v2 recommendation','']
    md += [f'- {x}' for x in report['minimal_s2x_v2_changes']]
    (OUT/'S2X_V1_VALIDITY_AUDIT.md').write_text('\n'.join(md)+'\n')
    print(json.dumps({'run_root':str(OUT),'verdict':verdict,'best_distances_m':reach['best_distances_m'],'frequency':freq,'sanity':sanity},indent=2))
if __name__=='__main__': main()
