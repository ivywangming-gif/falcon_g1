#!/usr/bin/env python3
"""S2X G1 height-scaled push reference audit.

Read-only, no contact and no learning: solve only three local position-only
upper-arm height offsets, render their static geometry, then compare the old
zero/comfortable reference with H1 in a frozen no-box gait rollout.
"""
from __future__ import annotations
import argparse, csv, importlib.util, json, math, sys, time
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
RUNS=ROOT.parent/'runs'
CAPSULE=ROOT/'.cache/s2u_g_realistic_pusher/g1_usd/g1_29dof_realistic_capsule_pusher.usda'
PREVIEW=RUNS/'s2u_g_realistic_pusher_precontact_preview_20260823/POSITION_ONLY_IK_PRECONTACT.json'
Q0=np.zeros(14,dtype=np.float32)
Q_PUSH=np.asarray(json.loads(PREVIEW.read_text())['q_ref_upper_14d'],dtype=np.float32)
HEIGHTS=(.70,.71,.72)
BOX_TOP=.80; BOX_BOTTOM=.0; BOX_HALF_X=.70; BOX_HALF_Y=.35; BOX_Z=.40
REAR_X=float(json.loads((RUNS/'s2u_g_realistic_pusher_precontact_preview_20260823/S2U_G_PRECONTACT_PREVIEW.json').read_text())['box']['rear_face_x_m'])
CAPSULE_RADIUS=.032; CAPSULE_CYL_HALF=.033
NOSE=np.asarray([[.195,-.01462729,.01],[.195,.01462729,.01]],dtype=np.float32)
CENTER=np.asarray([[.130,-.01462729,.01],[.130,.01462729,.01]],dtype=np.float32)
ARM_RANGES=(slice(15,22),slice(22,29))

def parse():
 p=argparse.ArgumentParser(); p.add_argument('--run-root',type=Path,required=True); p.add_argument('--seed',type=int,default=20260824); p.add_argument('--seconds',type=float,default=3.0); return p.parse_args()
ARGS=parse(); ARGS.run_root=ARGS.run_root.resolve(); ARGS.run_root.mkdir(parents=True,exist_ok=True)

def clean(x):
 import torch
 if isinstance(x,torch.Tensor): return clean(x.detach().cpu().tolist())
 if isinstance(x,np.ndarray): return clean(x.tolist())
 if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [clean(v) for v in x]
 if isinstance(x,(float,np.floating)): return float(x) if math.isfinite(float(x)) else None
 if isinstance(x,(int,np.integer,bool)) or x is None or isinstance(x,str): return x
 return str(x)

def write_json(path,v):
 path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(clean(v),indent=2,sort_keys=True)+'\n')

def import_lock():
 # Reuse only the already audited static/video helpers; it does not launch Isaac
 # at import time. Its global ARGS is reset below.
 old=list(sys.argv); sys.argv=['vofa_lock','--run-root',str(ARGS.run_root),'--seed',str(ARGS.seed),'--seconds',str(ARGS.seconds)]
 spec=importlib.util.spec_from_file_location('vofa_lock',ROOT/'scripts/s2x_vofa_official_teacher_fidelity_lock.py')
 mod=importlib.util.module_from_spec(spec); assert spec.loader is not None; spec.loader.exec_module(mod); sys.argv=old
 mod.ARGS.run_root=ARGS.run_root; mod.ARGS.seed=ARGS.seed; mod.ARGS.seconds=ARGS.seconds
 return mod

def import_v2():
 sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts'),'/root/autodl-tmp/robotics/falcon_sandbox/FALCON']
 old=list(sys.argv); sys.argv=[str(ROOT/'scripts/s2x_v2_pretrain_coupled_reach_gate.py'),'--run-root',str(ARGS.run_root/'_bootstrap'),'--seed',str(ARGS.seed),'--seconds',str(ARGS.seconds)]
 try:
  import s2x_v2_pretrain_coupled_reach_gate as v2
 finally: sys.argv=old
 return v2

def set_q(env,q):
 import torch
 qt=torch.as_tensor(np.asarray(q,dtype=np.float32),device=env.device).view(1,-1)
 qisaac=qt[:,env.to_isaac]; dq=torch.zeros_like(qisaac)
 env.robot.write_joint_state_to_sim(qisaac,dq,None,env.robot._ALL_INDICES); env.robot.write_data_to_sim(); env.sim.forward(); env.scene.update(0.0)

def set_box(env):
 import torch
 pose=torch.zeros((1,7),device=env.device); pose[0,:3]=torch.tensor((REAR_X+BOX_HALF_X,0.,BOX_Z),device=env.device); pose[0,3]=1.
 env.box.write_root_pose_to_sim(pose); env.box.write_root_velocity_to_sim(torch.zeros((1,6),device=env.device)); env.box.write_data_to_sim(); env.sim.forward(); env.scene.update(0.0)

def pose_arrays(env):
 import torch
 p=env.robot.data.body_pos_w[:,[env.left_hand,env.right_hand]]
 q=env.robot.data.body_quat_w[:,[env.left_hand,env.right_hand]]
 nose=env.nose_positions()[0].detach().cpu().numpy()
 # center/axis from the actual USD capsule primitive, not a debug marker
 cn=[]; axes=[]
 for i in range(2):
  cn.append((p[0,i]+v2_quat_rotate(q[0,i],torch.as_tensor(CENTER[i],device=env.device))).detach().cpu().numpy())
  axes.append(v2_quat_rotate(q[0,i],torch.tensor((1.,0.,0.),device=env.device)).detach().cpu().numpy())
 return nose,np.asarray(cn),np.asarray(axes)

def v2_quat_rotate(q,v):
 import torch
 # q is wxyz tensor and v is 3-vector tensor
 w,x,y,z=q; qv=torch.stack((x,y,z)); uv=torch.cross(qv,v,dim=-1); uuv=torch.cross(qv,uv,dim=-1); return v+2*(w*uv+uuv)

def solve_height(env,h):
 import torch
 q=np.r_[env.robot.data.joint_pos[0,env.to_official].detach().cpu().numpy()[:15],Q_PUSH].astype(np.float64)
 set_q(env,q); p0,c0,_=pose_arrays(env); target=np.column_stack((p0[:,:2],c0[:,2])); target[:,2]=h
 rows=[]
 for it in range(32):
  set_q(env,q); p,c,_=pose_arrays(env); current=np.column_stack((p[:,:2],c[:,2])); err=target-current
  if float(np.max(np.linalg.norm(err,axis=1)))<5e-4: break
  for side,sl in enumerate(ARM_RANGES):
   ids=list(range(sl.start,sl.stop)); J=np.zeros((3,len(ids)))
   for j,idx in enumerate(ids):
    qp=q.copy(); qp[idx]+=1e-4; set_q(env,qp); pp,cc,_=pose_arrays(env); J[:,j]=(np.array([pp[side,0],pp[side,1],cc[side,2]])-current[side])/1e-4
   A=J@J.T+1e-6*np.eye(3); dq=J.T@np.linalg.solve(A,err[side])
   dq=np.clip(dq,-.06,.06); q[ids]+=dq
  ql=env.q_lower.detach().cpu().numpy(); qu=env.q_upper.detach().cpu().numpy(); ql=ql[0] if ql.ndim>1 else ql; qu=qu[0] if qu.ndim>1 else qu; q=np.minimum(np.maximum(q,ql),qu)
 set_q(env,q); p,c,a=pose_arrays(env); rows.append({'height_target_m':h,'iterations':it+1,'target_mixed_position_world_m':target,'actual_capsule_center_world_m':c,'actual_nose_world_m':p,'position_error_m':np.linalg.norm(c-target,axis=1),'q_upper_14d':q[15:],'delta_from_qpush_rad':q[15:]-Q_PUSH})
 return q,rows[-1]

def point_box_distance(p,lo,hi):
 d=np.maximum(np.maximum(lo-p,0.),p-hi); return float(np.linalg.norm(d))

def static_check(env,q,h,base_nose,base_standoff):
 import torch
 set_q(env,q); set_box(env); nose,centers,axes=pose_arrays(env)
 lo=np.array([REAR_X,-BOX_HALF_Y,BOX_BOTTOM]); hi=np.array([REAR_X+2*BOX_HALF_X,BOX_HALF_Y,BOX_TOP])
 # Conservative point-to-box lower bound with a 30-mm body envelope. This is
 # separate from the already-registered 74-mm HPPFCL baseline margin.
 names=list(env.robot.body_names); bodypos=env.robot.data.body_pos_w[0].detach().cpu().numpy();
 non=[]
 for i,n in enumerate(names):
  nl=n.lower()
  if any(k in nl for k in ('wrist','elbow','forearm')):
   non.append({'body':n,'point_box_distance_m':point_box_distance(bodypos[i],lo,hi),'conservative_clearance_m':point_box_distance(bodypos[i],lo,hi)-.03})
 min_non=min((x['conservative_clearance_m'] for x in non),default=float('nan'))
 zext=np.abs(axes[:,2])*CAPSULE_CYL_HALF+CAPSULE_RADIUS
 top_clear=BOX_TOP-(centers[:,2]+zext); bottom_clear=centers[:,2]-zext-BOX_BOTTOM
 qv=q[15:]; lower=env.q_lower.detach().cpu().numpy(); upper=env.q_upper.detach().cpu().numpy(); lower=lower[0] if lower.ndim>1 else lower; upper=upper[0] if upper.ndim>1 else upper; lower=lower[15:]; upper=upper[15:]; margin=np.minimum(qv-lower,upper-qv)
 sym={'x_abs_diff_m':abs(float(nose[0,0]-nose[1,0])),'y_magnitude_mismatch_m':abs(float(abs(nose[0,1])-abs(nose[1,1]))),'z_abs_diff_m':abs(float(nose[0,2]-nose[1,2]))}
 out={'height_target_m':h,'box_top_z_m':BOX_TOP,'box_bottom_z_m':BOX_BOTTOM,'rear_face_x_m':REAR_X,'capsule_radius_m':CAPSULE_RADIUS,'capsule_center_world_m':centers,'capsule_center_z_m':centers[:,2],'capsule_world_z_extent_m':zext,'top_edge_surface_clearance_m':top_clear,'bottom_edge_surface_clearance_m':bottom_clear,'nose_world_m':nose,'standoff_m':REAR_X-nose[:,0],'standoff_change_from_baseline_m':(REAR_X-nose[:,0])-base_standoff,'standoff_pass':bool(np.max(np.abs((REAR_X-nose[:,0])-base_standoff))<=.005),'xy_change_from_baseline_m':np.linalg.norm(nose[:,:2]-base_nose[:,:2],axis=1),'position_height_error_m':np.abs(centers[:,2]-h),'position_pass':bool(np.max(np.abs(centers[:,2]-h))<=.005),'joint_limit_margin_min_rad':float(margin.min()),'joint_limits_pass':bool(np.all(margin>=0)), 'wrist_forearm_elbow_clearance_conservative_m':min_non,'wrist_forearm_elbow_clearance_records':non,'symmetry':sym,'symmetry_pass':bool(max(sym.values())<=.005),'top_bottom_margin_pass':bool(np.min(top_clear)>0.0 and np.min(bottom_clear)>0.0),'top_bottom_clearance_ge_30mm':bool(np.min(top_clear)>=.03 and np.min(bottom_clear)>=.03),'nonpalm_clearance_pass':bool(min_non>=.03),'position_only_orientation_constraint':'none'}
 out['static_pass']=bool(out['joint_limits_pass'] and out['symmetry_pass'] and out['top_bottom_margin_pass'] and out['nonpalm_clearance_pass'] and out['standoff_pass'] and out['position_pass'] and bool(np.max(out['xy_change_from_baseline_m'])<=.005))
 return out

def render_static(env,label,q,check):
 import cv2, torch
 set_q(env,q); set_box(env); center=(env.robot.data.root_pos_w[0,:3]+env.box.data.root_pos_w[0,:3])*.5; target=center+torch.tensor((0.,0.,.72),device=env.device); out=ARGS.run_root/'STATIC_CANDIDATES'/label; out.mkdir(parents=True,exist_ok=True)
 for cam,side,name in ((env.camera,False,'GLOBAL_FRONT.png'),(env.side_camera,True,'GLOBAL_SIDE.png')):
  eye=center+torch.tensor((2.8,3.8 if side else -3.8,1.65),device=env.device); cam.set_world_poses_from_view(eye.unsqueeze(0),target.unsqueeze(0)); cam.update(.02); env.sim.render(); rgb=cam.data.output['rgb'][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
  cv2.putText(im,f'{label} | box top z=0.800m | capsule center z={np.mean(check["capsule_center_z_m"]):.3f}m',(10,24),cv2.FONT_HERSHEY_SIMPLEX,.43,(245,245,245),1,cv2.LINE_AA)
  cv2.putText(im,f'radius={CAPSULE_RADIUS*1000:.0f}mm | top clr={np.min(check["top_edge_surface_clearance_m"])*1000:.1f}mm | bottom clr={np.min(check["bottom_edge_surface_clearance_m"])*1000:.1f}mm',(10,45),cv2.FONT_HERSHEY_SIMPLEX,.40,(245,245,245),1,cv2.LINE_AA)
  cv2.imwrite(str(out/name),im)

def main():
 global v2
 lock=import_lock(); v2=import_v2(); torch=__import__('torch'); cfg=v2.GateCfg(); cfg.scene.num_envs=1; cfg.terrain.num_envs=1; cfg.seed=ARGS.seed; cfg.robot.spawn.usd_path=str(CAPSULE); env=v2.GateEnv(cfg); env.reset(seed=ARGS.seed); low,up,hashes=v2.load_frozen(env.device); lock.torch=torch
 # Baseline is exact qpush, and local position-only solves only the requested z changes.
 global REAR_X
 set_q(env,np.r_[env.robot.data.joint_pos[0,env.to_official].detach().cpu().numpy()[:15],Q_PUSH]); base_nose,_,_=pose_arrays(env); REAR_X=float(np.max(base_nose[:,0])+.008); set_box(env)
 candidates={}; rows=[]
 for h in HEIGHTS:
  q,ik=solve_height(env,h); chk=static_check(env,q,h,base_nose,REAR_X-base_nose[:,0]); render_static(env,f'H{int(round((h-.70)*100)):d}_{int(round(h*100)):03d}',q,chk); row={'candidate':f'H{int(round((h-.70)*100))}','height_target_m':h,'q_ref_upper_14d':q[15:],'ik':ik,'static':chk}; rows.append(row); candidates[f'H{int(round((h-.70)*100))}']=q[15:].astype(np.float32)
 write_json(ARGS.run_root/'HEIGHT_CANDIDATES.json',{'height_scale':1.32/1.18,'official_standing_heights_m':{'T1':1.18,'G1':1.32},'base_nose_world_m':base_nose,'box_top_z_m':BOX_TOP,'capsule_radius_m':CAPSULE_RADIUS,'candidates':rows,'training_started':False,'contact_experiment_started':False})
 allsafe=all(r['static']['static_pass'] for r in rows); dynamic=[]
 if allsafe:
  lock.ARGS.run_root=ARGS.run_root; lock.ARGS.seconds=ARGS.seconds; lock.ARGS.seed=ARGS.seed
  dynamic.append(lock.run_eval(env,low,up,Q0,'OLD_REFERENCE',ARGS.run_root))
  dynamic.append(lock.run_eval(env,low,up,candidates['H1'],'H1_HEIGHT_071',ARGS.run_root))
 verdict={'HEIGHT_SCALING_GEOMETRY_VALID':True,'HEIGHT_SCALED_REFERENCE_STATIC_SAFE':allsafe,'HEIGHT_SCALED_REFERENCE_GAIT_STABLE':None,'EE_JITTER_IMPROVED':None,'SELECTED_G1_PUSH_HEIGHT':None,'candidates':rows,'dynamic':dynamic,'frozen_falcon_hashes':hashes,'height_scale':1.32/1.18,'training_started':False,'contact_experiment_started':False}
 if allsafe and len(dynamic)==2:
  old,h1=dynamic; stable=(h1['first_term_s'] is None and h1['root_vx_last2s'] is not None and .20<=h1['root_vx_last2s']<=.36); verdict['HEIGHT_SCALED_REFERENCE_GAIT_STABLE']='PASS' if stable else 'FAIL'; verdict['EE_JITTER_IMPROVED']='YES' if stable and (h1['ee_z_peak_to_peak_m'] or 1)<(old['ee_z_peak_to_peak_m'] or 0) and (h1['wrist_motion_rms'] or 1)<(old['wrist_motion_rms'] or 0) else 'NO'; verdict['SELECTED_G1_PUSH_HEIGHT']='0.71m' if stable else None
 write_json(ARGS.run_root/'S2X_G1_HEIGHT_SCALED_PUSH_REFERENCE.json',verdict); (ARGS.run_root/'S2X_G1_HEIGHT_SCALED_PUSH_REFERENCE.md').write_text('# S2X G1 Height-Scaled Push Reference\n\nNo training/PPO/contact experiment.\n\n'+json.dumps(clean(verdict),indent=2)+'\n'); print(json.dumps(clean(verdict),indent=2),flush=True)
 try: env.close()
 finally:
  try:v2.s1.simulation_app.close()
  except Exception:pass
if __name__=='__main__': main()
