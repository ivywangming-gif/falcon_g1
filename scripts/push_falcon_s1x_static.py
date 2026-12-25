#!/usr/bin/env python3
"""Bounded S1X static upper-reference comparison for M0/M1/M2."""
from __future__ import annotations
import argparse,json,math,sys,traceback
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[1]; FALCON=Path('/root/autodl-tmp/robotics/falcon_sandbox/FALCON')
sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts'),str(FALCON)]
from push_falcon_s1w_attach import context_from_frozen_geometry, compose, hand_state, elbows, angle, clearance, dynamic_leg_clearance, snapshot_payload, zero_stand
def clean(x):
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,(np.floating,float)):return float(x) if np.isfinite(x) else None
 if isinstance(x,(np.integer,int)) and not isinstance(x,bool):return int(x)
 return x if isinstance(x,(str,bool)) or x is None else str(x)
def dump(p,x):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(clean(x),indent=2,sort_keys=True)+'\n');t.replace(p)
def parse():
 p=argparse.ArgumentParser();p.add_argument('--run-root',type=Path,required=True);return p.parse_args()
def mode_frame(ctx,mode,m2):
 if mode!='M2':return ctx.support_local,ctx.physical
 support={s:np.asarray(m2['pads'][s]['contact_center_link_m'],dtype=float) for s in ('left','right')}
 # Generated pad front is aligned with the canonical physical palmar normal.
 return support,ctx.physical
def solve(ctx,snapshot,mode,m2,eta,start=None,nfev=260):
 from scipy.optimize import least_squares
 d,z,sep=map(float,eta);root=np.asarray(snapshot['root']);RR=np.asarray(snapshot['root_R']);lower=np.asarray(snapshot['q_lower']);prior=np.asarray(snapshot['q_upper']);support,physical=mode_frame(ctx,mode,m2);rear=np.array([root[0]+d,root[1],0.]);box=rear+np.array([.7,0,.4]);target={'left':np.array([rear[0]-.020,rear[1]+sep*.5,z]),'right':np.array([rear[0]-.020,rear[1]-sep*.5,z])}; distal_target=np.array([0,0,-1 if mode=='M0' else 1])
 old=ctx.support_local;ctx.support_local=support
 try:
  def res(up):
   qm=compose(ctx,lower,up);hands,data=hand_state(ctx,qm,root,RR,box);out=[]
   for side in ('left','right'):
    out.extend((hands[side]['support']-target[side])/.011);out.extend((hands[side]['normal']-np.array([1.,0,0]))/.075)
    if mode!='M2':out.extend((hands[side]['distal']-distal_target)/.13)
   e=elbows(ctx,data,root,RR);out.extend((np.array([e['left'],e['right']])-115.)/24.);out.extend((up-prior)/1.8);return np.asarray(out)
  r=least_squares(res,np.clip(prior if start is None else start,ctx.lower_limits+1e-6,ctx.upper_limits-1e-6),bounds=(ctx.lower_limits+1e-6,ctx.upper_limits-1e-6),max_nfev=nfev,ftol=2e-8,xtol=2e-8,gtol=2e-8);up=r.x;qm=compose(ctx,lower,up);hands,data=hand_state(ctx,qm,root,RR,box);e=elbows(ctx,data,root,RR);col=ctx.auditor.audit(qm,root,RR,box);w=clearance(col,('wrist','elbow','forearm'));body=min((float(v['signed_distance_m']) for v in col['per_link_box_clearance'].values() if v['group']!='hand_full'),default=float('inf'));dyn=dynamic_leg_clearance(ctx,d,float(root[2]));hm={};why=[]
  for side in ('left','right'):
   normal=angle(hands[side]['normal'],[1,0,0]);dist=0. if mode=='M2' else angle(hands[side]['distal'],distal_target);hm[side]={'support_world_m':hands[side]['support'],'normal_error_deg':normal,'distal_error_deg':dist,'gap_m':float(rear[0]-hands[side]['support'][0])}
  if col['self_collision']:why.append('SELF_COLLISION')
  if max(v['normal_error_deg'] for v in hm.values())>15:why.append('NORMAL_OVER_15')
  if mode!='M2' and max(v['distal_error_deg'] for v in hm.values())>30:why.append('DISTAL_OVER_30')
  if min(e.values())<90 or max(e.values())>145:why.append('ELBOW_OUTSIDE_90_145')
  if w<.015:why.append('WRIST_FOREARM_LT_15MM')
  if body<.005:why.append('BODY_CLEARANCE_LT_5MM')
  if dyn<.030:why.append('DYNAMIC_LEG_LT_30MM')
  o=float(r.cost+1000*len(why)+max(0,.020-w)*200)
  return {'mode':mode,'eta':{'d_surface_m':d,'z_contact_m':z,'hand_separation_m':sep},'q_upper_14d':up,'q_lower_15d':lower,'q_ref_29':np.r_[lower,up],'root_position_world_m':root,'root_rotation_world':RR,'box_center_world_m':box,'box_rear_plane_world_x':float(rear[0]),'hands':hm,'elbow_angle_deg':e,'wrist_forearm_clearance_m':w,'nonhand_clearance_m':body,'dynamic_min_leg_clearance_m':dyn,'self_collision':bool(col['self_collision']),'hard_reasons':why,'hard_pass':not why,'objective':o,'solver':{'cost':float(r.cost),'nfev':int(r.nfev),'success':bool(r.success)}}
 finally:ctx.support_local=old
def rank(x):return(not x['hard_pass'],x['objective'],-x['wrist_forearm_clearance_m'],-x['dynamic_min_leg_clearance_m'])
def render(root,ctx,selected):
 import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt;import pinocchio as pin
 fig,ax=plt.subplots(len(selected),2,figsize=(14,3.5*len(selected)),constrained_layout=True)
 edges=(('pelvis','left_hip_pitch_link'),('left_hip_pitch_link','left_knee_link'),('left_knee_link','left_ankle_roll_link'),('pelvis','right_hip_pitch_link'),('right_hip_pitch_link','right_knee_link'),('right_knee_link','right_ankle_roll_link'),('torso_link','left_shoulder_pitch_link'),('left_shoulder_pitch_link','left_elbow_link'),('left_elbow_link','left_wrist_yaw_link'),('torso_link','right_shoulder_pitch_link'),('right_shoulder_pitch_link','right_elbow_link'),('right_elbow_link','right_wrist_yaw_link'))
 for i,x in enumerate(selected):
  q=compose(ctx,np.asarray(x['q_lower_15d']),np.asarray(x['q_upper_14d']));d=ctx.model.createData();pin.forwardKinematics(ctx.model,d,q);pin.updateFramePlacements(ctx.model,d);r=np.asarray(x['root_position_world_m']);R=np.asarray(x['root_rotation_world']);pt={n:r+R@d.oMf[ctx.model.getFrameId(n)].translation for a,b in edges for n in (a,b)};box=np.asarray(x['box_center_world_m']);rear=x['box_rear_plane_world_x']
  for a,pr,title in ((ax[i,0],(1,2),'front'),(ax[i,1],(0,2),'side')):
   for u,v in edges:a.plot([pt[u][pr[0]],pt[v][pr[0]]],[pt[u][pr[1]],pt[v][pr[1]]],'-o',ms=2,lw=1.4,c='#263238')
   if title=='front':a.add_patch(plt.Rectangle((box[1]-.35,0),.7,.8,fill=False,ec='#a04000',lw=2))
   else:a.add_patch(plt.Rectangle((rear,0),1.4,.8,fill=False,ec='#a04000',lw=2))
   a.set_aspect('equal');a.grid(alpha=.2);a.set_title(title)
  h=x['hands'];e=x['elbow_angle_deg'];z=x['eta'];ax[i,0].set_title(f"{x['candidate_id']} {x['mode']} | d={z['d_surface_m']:.3f} z={z['z_contact_m']:.3f} sep={z['hand_separation_m']:.3f} | normal={h['left']['normal_error_deg']:.1f}/{h['right']['normal_error_deg']:.1f} distal={h['left']['distal_error_deg']:.1f}/{h['right']['distal_error_deg']:.1f} elbow={e['left']:.0f}/{e['right']:.0f} wrist={x['wrist_forearm_clearance_m']*1000:.0f}mm leg={x['dynamic_min_leg_clearance_m']*1000:.0f}mm",fontsize=8,loc='left')
 path=root/'S1X_CONTACT_MODE_STATIC_6WAY.png';fig.savefig(path,dpi=180);plt.close(fig);return str(path)
def main():
 a=parse();root=a.run_root.resolve();root.mkdir(parents=True,exist_ok=True);m2=json.loads((root/'m2_adapter/s1x_m2_adapter_manifest.json').read_text());ctx=context_from_frozen_geometry();print('S1X_STATIC_STAGE=GEOMETRY_READY',flush=True)
 from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
 from falcon_g1.verified_push_executor import VerifiedPushExecutor,PushReset
 app=VerifiedPushExecutor.launch_app(enable_cameras=False);ex=VerifiedPushExecutor(root,render=False);print('S1X_STATIC_STAGE=APP_READY',flush=True)
 try:
  ex.construct();print('S1X_STATIC_STAGE=EXECUTOR_CONSTRUCTED',flush=True);ex.reset(PushReset(upper_q_14d=np.asarray(DEFAULT_JOINT_POS[15:],dtype=np.float32),rear_face_x_m=4.));print('S1X_STATIC_STAGE=RESET_DONE',flush=True);state,_=zero_stand(ex,duration_s=2.,upper=np.asarray(DEFAULT_JOINT_POS[15:],dtype=np.float32));snap=snapshot_payload(state);dump(root/'s1x_attach_lower_s0.json',snap);print('S1X_STATIC_STAGE=S0_DONE',flush=True);from scipy.stats import qmc
  bounds=np.array([[.285,.345],[.62,.75],[.28,.52]]);allrows=[];selected=[]
  for mode,seed in (('M0',101),('M1',102),('M2',103)):
   u=qmc.Sobol(3,scramble=True,seed=seed).random_base2(5)[:24];rows=[solve(ctx,snap,mode,m2,qmc.scale(v,bounds[:,0],bounds[:,1])) for v in u];
   for x in sorted(rows,key=rank)[:6]:rows.append(solve(ctx,snap,mode,m2,np.array(list(x['eta'].values())),start=x['q_upper_14d'],nfev=600))
   rows=sorted(rows,key=rank);keep=( [x for x in rows if x['hard_pass']] or rows)[:2]
   for j,x in enumerate(keep):x['candidate_id']=f'{mode}_{chr(65+j)}';np.savez_compressed(root/f"{x['candidate_id']}_reference.npz",q_upper_14d=x['q_upper_14d'],q_lower_15d=x['q_lower_15d'],eta=np.array(list(x['eta'].values())));selected.append(x)
   allrows+=rows
  image=render(root,ctx,selected);payload={'status':'PASS','S1X_STATIC':{'samples_per_mode':24,'local_refine_top':6,'contact_gap_m':.020,'s0':'official stable zero-command lower'},'m2_adapter':m2,'selected':selected,'all_candidates':allrows,'image':image};dump(root/'s1x_static_candidates.json',payload);print('S1X_STATIC=PASS')
 finally:
  ex.close();[app.update() for _ in range(3)];app.close(wait_for_replicator=False,skip_cleanup=False)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  import traceback;print(traceback.format_exc(),flush=True);raise
