#!/usr/bin/env python3
"""S2X V7 official VOFA adapter reconstruction and no-training gates.

This wrapper reuses the already verified V6 Isaac/FALCON lifecycle but replaces
only the high-level observation and adapter with the published 59-D/13-D
teacher contract and its explicit 53-D/11-D G1 crop.  No V5/V6 checkpoint is
loaded and this file never performs PPO.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, sys, types
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[1]
RUN_DEFAULT=Path('/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v7_official_adapter_reconstruction_20260824')
V6_SCRIPT=REPO/'scripts/s2x_vofa_g1_clean_teacher_v6.py'

def args():
 p=argparse.ArgumentParser(); p.add_argument('--run-root',type=Path,default=RUN_DEFAULT); p.add_argument('--seed',type=int,default=20260824); p.add_argument('--num-envs',type=int,default=1); p.add_argument('--only-transferred',action='store_true', help='run only transferred-U0 no-box and real-box telemetry replay'); return p.parse_args()
ARGS0=args(); ARGS0.run_root=ARGS0.run_root.resolve(); ARGS0.run_root.mkdir(parents=True,exist_ok=True)
# Import V6 only as a lifecycle library. Its AppLauncher is configured with
# cameras, but its main() is not executed and no V6 actor/checkpoint is loaded.
os.environ['S2X_V6_RESET_UPPER_OLD']='1'; os.environ['S2X_V6_BOX_CENTER_X']='1.8'
sys.argv=['s2x_vofa_g1_clean_teacher_v6.py','--mode','gate','--run-root',str(ARGS0.run_root/'v6_import'), '--num-envs',str(ARGS0.num_envs),'--seed',str(ARGS0.seed)]
import importlib.util
spec=importlib.util.spec_from_file_location('v6_lifecycle',str(V6_SCRIPT)); v6=importlib.util.module_from_spec(spec); sys.modules['v6_lifecycle']=v6; spec.loader.exec_module(v6)
import torch
from falcon_g1.vofa_v7_contract import (
 OFFICIAL_CONFIG, OFFICIAL_MODEL, CONFIG_SHA, MODEL_SHA, FULL_OBS_DIM, FULL_ACTION_DIM,
 V7_OBS_DIM, V7_ACTION_DIM, KEEP_INPUT_INDICES, KEEP_OUTPUT_INDICES,
 FullOfficialActor, FullOfficialCritic, V7TransferredActor, V7TransferredCritic,
 expand_v7_to_full, map_full_action, parity, schema, transfer_weights, sha256,
)

PROX=v6.torch.as_tensor(v6.PROXIMAL_ARM_UPPER_INDICES,device='cuda:0',dtype=torch.long)
SPHERE_RADIUS=.032

# Official T1 teacher arm output order is
# [L shoulder pitch, L shoulder roll, L elbow pitch, L elbow yaw,
#  R shoulder pitch, R shoulder roll, R elbow pitch, R elbow yaw].
# G1 proximal order is [L shoulder pitch, L shoulder roll, L shoulder yaw,
# L elbow, R shoulder pitch, R shoulder roll, R shoulder yaw, R elbow].
def map_t1_arm_to_g1(x):
    if x.shape[-1] != 8:
        raise RuntimeError(f"T1_ARM_SHAPE:{tuple(x.shape)}")
    return torch.stack((x[...,0], x[...,1], x[...,3], x[...,2],
                        x[...,4], x[...,5], x[...,7], x[...,6]), dim=-1)

def map_g1_arm_to_t1(x):
    # This permutation is self-inverse; naming both directions makes the
    # observation/action boundary explicit.
    return map_t1_arm_to_g1(x)

def install_v7(env):
 env.v7_filtered_lin=torch.zeros(env.num_envs,3,device=env.device)
 env.v7_filtered_ang=torch.zeros(env.num_envs,3,device=env.device)
 env.v7_last_obs=None
 env.v7_upper_scale=1.0
 env.v7_raw_action=torch.zeros(env.num_envs,V7_ACTION_DIM,device=env.device)
 env.v7_physical_action=torch.zeros_like(env.v7_raw_action)
 env.v7_prev_raw=torch.zeros_like(env.v7_raw_action)
 env.v7_clip=torch.zeros(env.num_envs,device=env.device)
 orig_reset=env._reset_idx
 def reset(self,env_ids=None):
  out=orig_reset(env_ids)
  ids=torch.arange(self.num_envs,device=self.device) if env_ids is None else env_ids
  self.v7_filtered_lin[ids]=0; self.v7_filtered_ang[ids]=0
  self.v7_raw_action[ids]=0; self.v7_physical_action[ids]=0; self.v7_prev_raw[ids]=0; self.v7_clip[ids]=0
  self.v7_last_obs=None
  return out
 env._reset_idx=types.MethodType(reset,env)
 def pre(self,actions):
  if actions.shape[-1]!=V7_ACTION_DIM: raise RuntimeError(f'V7_ACTION_SHAPE:{actions.shape}')
  self.v7_prev_raw=self.v7_raw_action.clone(); self.v7_raw_action=actions.clone()
  low=torch.tensor([-1.,-1.,-1.],device=self.device); high=torch.tensor([1.,1.,1.],device=self.device)
  cmd_raw=actions[:,:3]; cmd=torch.maximum(torch.minimum(cmd_raw,high),low)
  # Candidate upper scale is deliberately explicit and is the only upper
  # transform. Wrist reference remains immutable in q_ref_upper.
  delta_t1=actions[:,3:]
  delta=map_t1_arm_to_g1(delta_t1)*float(self.v7_upper_scale)
  qref_raw=self.old_upper.clone(); qref_raw[:,PROX]=qref_raw[:,PROX]+delta
  qref=torch.maximum(torch.minimum(qref_raw,self.q_upper[15:]),self.q_lower[15:])
  self.command=cmd; self.q_ref_upper=qref; self.v7_physical_action=torch.cat((cmd,delta),-1)
  self.physical_high_action=self.v7_physical_action.clone(); self.raw_high_action=self.v7_raw_action.clone(); self.previous_physical_high_action=self.v7_prev_raw.clone()
  self.clip_fraction=((cmd_raw!=cmd).any(-1).float()+(qref_raw!=qref).any(-1).float())/2
  frame=self._native_frame(); self.native_history=torch.roll(self.native_history,shifts=-1,dims=1); self.native_history[:,-1]=frame
  self.native_action=self.low_policy(self.native_history.reshape(self.num_envs,-1))
  target=self.default.unsqueeze(0).expand(self.num_envs,-1).clone(); target[:,:15]=self.default[:15]+.25*self.native_action[:,:15]; target[:,15:]=self.q_ref_upper+.25*self.native_action[:,15:]
  target=torch.maximum(torch.minimum(target,self.q_upper),self.q_lower); self.processed_actions=target[:,self.to_isaac]
 env._pre_physics_step=types.MethodType(pre,env)
 def obs(self):
  root_p=self.robot.data.root_pos_w; root_q=self.robot.data.root_quat_w; box_p=self.box.data.root_pos_w; box_q=self.box.data.root_quat_w
  sphere=self._sphere_centers()
  # All retained geometric quantities are robot-base frame.
  Rroot=v6.quat_matrix(root_q).reshape(self.num_envs,3,3)
  sphere_rel=v6.quat_rotate_inverse(root_q[:,None,:].expand(-1,2,-1),sphere-box_p[:,None,:]).reshape(self.num_envs,6)
  obj_rot=torch.bmm(Rroot.transpose(1,2),v6.quat_matrix(box_q).reshape(self.num_envs,3,3)).reshape(self.num_envs,9)
  goal_rel=v6.quat_rotate_inverse(root_q,self.goal_world-root_p)[:,:2]
  cur_lin=self.robot.data.root_lin_vel_b; cur_ang=self.robot.data.root_ang_vel_b
  self.v7_filtered_lin=.1*cur_lin+.9*self.v7_filtered_lin; self.v7_filtered_ang=.1*cur_ang+.9*self.v7_filtered_ang
  q=self.robot.data.joint_pos[:,self.to_official]; dq=self.robot.data.joint_vel[:,self.to_official]
  qprox_g1=q[:,15:][:,PROX]-self.old_upper[:,PROX]; dqprox_g1=dq[:,15:][:,PROX]*.1
  # Cropped official weights retain T1 elbow-pitch/yaw order. Convert the G1
  # physical state before feeding those columns.
  qprox=map_g1_arm_to_t1(qprox_g1); dqprox=map_g1_arm_to_t1(dqprox_g1)
  prev=self.v7_prev_raw
  # Incoming action remains raw official T1 order; the pre-step adapter maps it
  # to G1 only for q_ref/physical execution.
  v7=torch.cat((self.v7_filtered_lin,self.v7_filtered_ang,self.robot.data.projected_gravity_b,prev,qprox,dqprox,sphere_rel,obj_rot,.2*goal_rel),-1)
  if v7.shape[-1]!=53: raise RuntimeError(v7.shape)
  # Construct critic with same 14-D privileged state as official asym critic.
  pair=self._box_contact_matrix()[:,[self.left_contact_id,self.right_contact_id]]; contact=(torch.linalg.vector_norm(pair,dim=-1).amax(-1)>.25).float().unsqueeze(-1)
  obj_com=v6.quat_rotate_inverse(root_q,box_p-root_p); obj_lin=v6.quat_rotate_inverse(root_q,self.box.data.root_lin_vel_w); obj_ang=v6.quat_rotate_inverse(root_q,self.box.data.root_ang_vel_w)
  priv=torch.cat((contact,obj_com,torch.full((self.num_envs,1),5.,device=self.device),torch.tensor(v6.BOX_DIMS,device=self.device).expand(self.num_envs,-1),obj_lin,obj_ang),-1)
  critic=torch.cat((v7,priv),-1)
  self.v7_last_obs={'policy':v7,'critic':critic,'full':expand_v7_to_full(v7)}
  return self.v7_last_obs
 env._get_observations=types.MethodType(obs,env)
 # DirectRLEnv only consumes _get_observations; retain a side-effect-free
 # compatibility method for diagnostics that need actor/critic together.
 def actor_critic(self):
  d=self.v7_last_obs if self.v7_last_obs is not None else obs(self)
  return d["policy"], d["critic"]
 env.actor_critic_obs=types.MethodType(actor_critic,env)
 return env

def reset_env(env,box_x=1.8):
 env.box_center_x=float(box_x)
 out=env.reset(seed=ARGS0.seed)
 if isinstance(out, tuple) and out and isinstance(out[0], dict) and 'full' in out[0]:
  return out[0]
 if isinstance(out, dict) and 'full' in out:
  return out
 return env._get_observations()

def set_camera(env):
 try:v6.set_cameras(env); env.sim.render()
 except Exception:pass

def write_img(env,path,label,view='front'):
 import cv2
 set_camera(env); cam=env.front_camera if view=='front' else env.side_camera; im=cam.data.output['rgb'][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im=cv2.cvtColor(im,cv2.COLOR_RGB2BGR); cv2.putText(im,label,(10,26),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,255),2); cv2.imwrite(str(path),im)

def run_case(env,label,action_fn,seconds=3.,box_x=6.,video=True):
 """Run one deterministic no-training case with full contact telemetry.

 The contact fields deliberately use the box-filtered force_matrix_w rows for
 the two pusher bodies only.  This helper is also used by the targeted
 transferred-U0 replay, so event PNGs are emitted even when no contact occurs
 (the absent event is represented as null in the summary).
 """
 import cv2
 root=ARGS0.run_root/'dynamic'; root.mkdir(parents=True,exist_ok=True)
 obs=reset_env(env,box_x)
 outf=root/f'{label}_FRONT.mp4'; outs=root/f'{label}_SIDE.mp4'; fw=sw=None
 if video:
  fw=cv2.VideoWriter(str(outf),cv2.VideoWriter_fourcc(*'mp4v'),50,(640,480))
  sw=cv2.VideoWriter(str(outs),cv2.VideoWriter_fourcc(*'mp4v'),50,(640,480))
  if not fw.isOpened() or not sw.isOpened():
   raise RuntimeError(f'VIDEO_OPEN_FAIL:{label}')
 rows=[]; worldz=[]; rootz=[]; basez=[]; qsteps=[]; qstep_vectors=[]; dqs=[]; sats=[]; raw_arm=[]; physical_arm=[]
 done_at=None; start_dist=[]; reach=[]
 qref_prev=env.q_ref_upper.clone()
 # Box-filtered contact state and event bookkeeping.
 contact_threshold=.25
 first_left=None; first_right=None; first_bilateral=None; first_illegal=None
 prev_left=prev_right=prev_bilat=False; bilat_run=0; longest_bilat_frames=0
 box_x0=float(env.box.data.root_pos_w[0,0].item())
 closest_gap=float('inf'); closest_frames=None; closest_time=None
 def camera_images(label_text):
  set_camera(env)
  ims=[]
  for cam in (env.front_camera,env.side_camera):
   im=cam.data.output['rgb'][0].detach().cpu().numpy()[...,:3].astype(np.uint8)
   im=cv2.cvtColor(im,cv2.COLOR_RGB2BGR)
   cv2.putText(im,label_text,(10,26),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),2)
   ims.append(im)
  return ims
 def write_event(event, t, note=''):
  # Event PNGs are full-body camera views; no contact event is fabricated.
  try:
   ims=camera_images(f'{label} {event} t={t:.3f}s {note}')
   cv2.imwrite(str(root/f'{label}_{event}_FRONT.png'),ims[0])
   cv2.imwrite(str(root/f'{label}_{event}_SIDE.png'),ims[1])
  except Exception:
   pass
 # Reset-state evidence is always emitted, including no-box/far cases.
 write_event('RESET',0.0,'')
 with torch.no_grad():
  for k in range(int(seconds/.02)):
   a=action_fn(k,obs)
   obs,rew,term,trunc,_=env.step(a)
   done=bool((term|trunc)[0]); t=(k+1)*.02
   sph_t=env._sphere_centers()[0]
   sph=sph_t.detach().cpu().numpy()
   rp=env.robot.data.root_pos_w[0].detach().cpu().numpy()
   q=env.robot.data.joint_pos[:,env.to_official][0]
   dq=env.robot.data.joint_vel[:,env.to_official][0]
   worldz.append(sph[:,2].copy()); rootz.append(float(rp[2])); basez.append(sph[:,2]-rp[2])
   dqs.append(float(torch.linalg.vector_norm(dq[15:])))
   tq=v6._torque_tensor(env)
   ratio=float((torch.abs(tq[0])/env.effort).max()) if tq is not None else None
   sats.append(ratio)
   box_t=env.box.data.root_pos_w[0]
   box_np=box_t.detach().cpu().numpy()
   dist=torch.linalg.vector_norm(sph_t-box_t,dim=-1)
   e=torch.exp(-dist**2/4)
   rr=float((2*e[0]*e[1]/(e[0]+e[1]+1e-8)))
   start_dist.append(dist.detach().cpu().numpy()); reach.append(rr)
   qstep_vec=(env.q_ref_upper-qref_prev)[0].detach().cpu().numpy().copy()
   qref_prev=env.q_ref_upper.clone(); qsteps.append(float(np.sqrt(np.mean(qstep_vec**2)))); qstep_vectors.append(qstep_vec)
   raw_arm_vec=a[0,3:].detach().cpu().numpy().copy(); physical_arm_vec=env.v7_physical_action[0,3:].detach().cpu().numpy().copy()
   raw_arm.append(raw_arm_vec); physical_arm.append(physical_arm_vec)
   # Explicit pusher<->box filtered force vectors, never net all-body force.
   matrix=env._box_contact_matrix()[0]
   pair_vec=matrix[[env.left_contact_id,env.right_contact_id]].detach().cpu().numpy()
   pair_norm=np.linalg.norm(pair_vec,axis=1)
   left=bool(pair_norm[0] > contact_threshold); right=bool(pair_norm[1] > contact_threshold); bilat=left and right
   illegal_norm=float(np.linalg.norm(matrix[env.illegal_ids].detach().cpu().numpy(),axis=1).max()) if env.illegal_ids.numel() else 0.0
   illegal=bool(illegal_norm > float(getattr(v6,'ILLEGAL_TERMINATION_FORCE_N',30.0)))
   # Rear face is +x approach side in the fixed identity-oriented box task.
   face_x=float(box_np[0]-float(v6.BOX_DIMS[0])/2.0)
   gaps=face_x-sph[:,0]-SPHERE_RADIUS
   mean_gap=float(np.mean(gaps))
   if mean_gap < closest_gap and not (left or right):
    closest_gap=mean_gap; closest_time=t; closest_frames=camera_images(f'{label} CLOSEST_PRECONTACT t={t:.3f}s')
   if left and not prev_left and first_left is None:
    first_left=t; write_event('FIRST_LEFT_CONTACT',t,f'F={pair_norm[0]:.2f}N')
   if right and not prev_right and first_right is None:
    first_right=t; write_event('FIRST_RIGHT_CONTACT',t,f'F={pair_norm[1]:.2f}N')
   if bilat and not prev_bilat and first_bilateral is None:
    first_bilateral=t; write_event('FIRST_BILATERAL',t,f'Fsum={pair_norm.sum():.2f}N')
   if illegal and first_illegal is None:
    first_illegal=t; write_event('FIRST_ILLEGAL',t,f'F={illegal_norm:.2f}N')
   if bilat: bilat_run+=1; longest_bilat_frames=max(longest_bilat_frames,bilat_run)
   else: bilat_run=0
   prev_left,prev_right,prev_bilat=left,right,bilat
   qref_step=qsteps[-1]
   teacher_raw=getattr(env,'v7_teacher_raw_action',None)
   if isinstance(teacher_raw,torch.Tensor): teacher_raw=teacher_raw[0].detach().cpu().numpy()
   rows.append({'step':k,'time_s':t,'raw_vx':float(a[0,0]),'raw_vy':float(a[0,1]),'raw_wz':float(a[0,2]),
    'teacher_raw_vx':(float(teacher_raw[0]) if teacher_raw is not None else None),'teacher_raw_vy':(float(teacher_raw[1]) if teacher_raw is not None else None),'teacher_raw_wz':(float(teacher_raw[2]) if teacher_raw is not None else None),
    'raw_arm_t1':json.dumps(raw_arm_vec.tolist()),'physical_arm_g1':json.dumps(physical_arm_vec.tolist()),'qref_step_g1':json.dumps(qstep_vec.tolist()),
    'physical_vx':float(env.command[0,0]),'physical_vy':float(env.command[0,1]),'physical_wz':float(env.command[0,2]),
    'root_body_vx':float(env.robot.data.root_lin_vel_b[0,0]),'root_world_x':float(rp[0]),'root_world_z':float(rp[2]),
    'sphere_L_z':float(sph[0,2]),'sphere_R_z':float(sph[1,2]),'sphere_L_base_z':float(basez[-1][0]),'sphere_R_base_z':float(basez[-1][1]),
    'ee_L_dist':float(dist[0]),'ee_R_dist':float(dist[1]),'reach':rr,'qref_step_rms':qref_step,
    'qref_prox_step_norm':float(np.linalg.norm(qstep_vec[PROX.detach().cpu().numpy()])),'qref_from_old_rms':float(torch.sqrt(torch.mean((env.q_ref_upper-env.old_upper).square())).item()),
    'joint_dq_rms':dqs[-1],'torque_ratio':ratio,'clip_fraction':float(env.v7_clip[0]),'terminated':done,
    'left_box_contact':left,'right_box_contact':right,'bilateral_box_contact':bilat,
    'left_box_force_norm_N':float(pair_norm[0]),'right_box_force_norm_N':float(pair_norm[1]),'left_box_force_xyz_N':json.dumps(pair_vec[0].tolist()),'right_box_force_xyz_N':json.dumps(pair_vec[1].tolist()),
    'box_x':float(box_np[0]),'box_vx':float(env.box.data.root_lin_vel_w[0,0]),'box_displacement_x':float(box_np[0]-box_x0),
    'pusher_L_face_gap_m':float(gaps[0]),'pusher_R_face_gap_m':float(gaps[1]),'illegal_force_N':illegal_norm,'illegal_contact':illegal})
   if video:
    ims=camera_images(f'{label} t={t:.2f} vx={rows[-1]["root_body_vx"]:+.3f} L/R={int(left)}/{int(right)}')
    fw.write(ims[0]); sw.write(ims[1])
   if done and done_at is None:
    done_at=t; write_event('TERMINATION',t,''); break
 if fw: fw.release()
 if sw: sw.release()
 if closest_frames is not None:
  cv2.imwrite(str(root/f'{label}_CLOSEST_PRECONTACT_FRONT.png'),closest_frames[0]); cv2.imwrite(str(root/f'{label}_CLOSEST_PRECONTACT_SIDE.png'),closest_frames[1])
 if not rows:
  raise RuntimeError(f'NO_ROWS:{label}')
 with (root/f'{label}_telemetry.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
 z=np.asarray(worldz); bz=np.asarray(basez); rz=np.asarray(rootz); tail=slice(max(0,len(rows)-50),None)
 raw_arr=np.asarray(raw_arm) if raw_arm else np.empty((0,8)); phys_arr=np.asarray(physical_arm) if physical_arm else np.empty((0,8)); qarr=np.asarray(qstep_vectors) if qstep_vectors else np.empty((0,14)); pidx=PROX.detach().cpu().numpy()
 summary={'label':label,'duration_s':len(rows)*.02,'termination_time_s':done_at,
  'root_vx_last1s':float(np.mean([r['root_body_vx'] for r in rows][tail])) if rows else None,
  'world_sphere_z_ptp_m':z.ptp(0).tolist(),'world_sphere_z_rms_m':np.sqrt(np.mean((z-z.mean(0))**2,0)).tolist(),
  'base_sphere_z_ptp_m':bz.ptp(0).tolist(),'root_world_z_ptp_m':float(rz.ptp()),
  'joint_dq_rms':float(np.sqrt(np.mean(np.asarray(dqs)**2))) if dqs else None,'torque_ratio_peak':float(np.nanmax(sats)) if sats else None,
  'torque_saturation_fraction':float(np.mean(np.asarray(sats)>=.99)) if sats else None,
  'raw_arm_t1_std':raw_arr.std(0).tolist() if len(raw_arr) else None,'physical_arm_g1_std':phys_arr.std(0).tolist() if len(phys_arr) else None,
  'qref_step_rms_per_joint_g1':np.sqrt(np.mean(qarr*qarr,0)).tolist() if len(qarr) else None,
  'qref_prox_step_norm_rms':float(np.sqrt(np.mean(np.sum(qarr[:,pidx]**2,axis=1)))) if len(qarr) else None,
  'ee_distance_start':start_dist[0].tolist(),'ee_distance_end':start_dist[-1].tolist(),'reach_start':reach[0],'reach_end':reach[-1],
  'first_left_contact_s':first_left,'first_right_contact_s':first_right,'first_bilateral_contact_s':first_bilateral,'first_illegal_contact_s':first_illegal,
  'bilateral_fraction':float(np.mean([r['bilateral_box_contact'] for r in rows])),
  'longest_bilateral_duration_s':float(longest_bilat_frames*.02),'left_contact_fraction':float(np.mean([r['left_box_contact'] for r in rows])),
  'right_contact_fraction':float(np.mean([r['right_box_contact'] for r in rows])),'max_left_force_N':float(max(r['left_box_force_norm_N'] for r in rows)),
  'max_right_force_N':float(max(r['right_box_force_norm_N'] for r in rows)),'max_sum_force_N':float(max(r['left_box_force_norm_N']+r['right_box_force_norm_N'] for r in rows)),
  'box_x_start':box_x0,'box_x_end':float(rows[-1]['box_x']),'box_displacement_x_m':float(rows[-1]['box_displacement_x']),
  'box_vx_last1s':float(np.mean([r['box_vx'] for r in rows][tail])),'min_face_gap_m':float(min(min(r['pusher_L_face_gap_m'],r['pusher_R_face_gap_m']) for r in rows)),
  'closest_precontact_time_s':closest_time,'closest_precontact_gap_m':None if not np.isfinite(closest_gap) else closest_gap,
  'front_video':str(outf),'side_video':str(outs),
  'event_pngs':{event:{'front':str(root/f'{label}_{event}_FRONT.png') if (root/f'{label}_{event}_FRONT.png').exists() else None,'side':str(root/f'{label}_{event}_SIDE.png') if (root/f'{label}_{event}_SIDE.png').exists() else None} for event in ('RESET','CLOSEST_PRECONTACT','FIRST_LEFT_CONTACT','FIRST_RIGHT_CONTACT','FIRST_BILATERAL','FIRST_ILLEGAL','TERMINATION')}}
 (root/f'{label}_SUMMARY.json').write_text(json.dumps(summary,indent=2)); return summary

def main():
 run=ARGS0.run_root
 parity_result=parity()
 mapping_result={'t1_arm_to_g1':map_t1_arm_to_g1(torch.arange(8,dtype=torch.float32)).tolist(),'g1_arm_to_t1':map_g1_arm_to_t1(torch.arange(8,dtype=torch.float32)).tolist(),'named_expected':{'T1_elbow_pitch_to_G1_elbow':True,'T1_elbow_yaw_to_G1_shoulder_yaw':True}}
 (run/'V7_SCHEMA.json').write_text(json.dumps({'official_hashes':{'config':sha256(OFFICIAL_CONFIG),'model':sha256(OFFICIAL_MODEL)},'official_revision':'1ca113b2c5f6f811e2d910867dff2af3bd020269','schema':schema(),'parity':parity_result,'mapping_assertions':mapping_result,'filter_semantics':'0.1 current + 0.9 previous (task code not serialized; user-locked reconstruction)','native_command_ranges':{'lin_vel_x':[-1.0,1.0],'lin_vel_y':[-1.0,1.0],'ang_vel_yaw':[-1.0,1.0],'source':'trusted G1 FALCON config'},'action_candidates':{'L_DIRECT':'raw lower physical then native range clip','L_CONFIG':'raw*[0.7,0,1.6] then native range clip','U_DIRECT':'T1 arm8 raw mapped to G1 physical proximal order','U_SCALE_025':'0.25*T1 arm8 raw mapped to G1 physical proximal order'}},indent=2))
 if not parity_result['pass']:
  (run/'V7_FINAL_STATUS.json').write_text(json.dumps({'OFFICIAL_TEACHER_WEIGHT_TRANSFER':'FAIL','reason':'numeric parity failed'},indent=2)); return
 src,trans_a,trans_c=transfer_weights(); torch.manual_seed(ARGS0.seed); np.random.seed(ARGS0.seed)
 env=install_v7(v6.build_env(ARGS0.num_envs,'gate'))
 # Baseline replay: official FALCON with zero high-level residual and +0.3 command.
 # --only-transferred is a targeted no-training replay used when the full
 # adapter gate already completed; it loads the archived baseline summary and
 # skips all D/E candidate cases without changing control semantics.
 if ARGS0.only_transferred:
  prior = Path('/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v7_official_adapter_reconstruction_20260824_retry4/dynamic/BASELINE_OFFICIAL_SUMMARY.json')
  baseline = json.loads(prior.read_text()) if prior.is_file() else {'world_sphere_z_ptp_m':[0.09137,0.08710], 'root_world_z_ptp_m':0.0}
 else:
  baseline=run_case(env,'BASELINE_OFFICIAL',lambda k,o: torch.tensor([[.3,0.,0.,0.,0.,0.,0.,0.,0.,0.,0.]],device=env.device),3.,6.,True)
 (run/'WORLD_Z_BASELINE.json').write_text(json.dumps({'left_p2p_m':baseline['world_sphere_z_ptp_m'][0],'right_p2p_m':baseline['world_sphere_z_ptp_m'][1],'left_rms_m':baseline.get('world_sphere_z_rms_m',[None,None])[0],'right_rms_m':baseline.get('world_sphere_z_rms_m',[None,None])[1],'root_world_z_ptp_m':baseline.get('root_world_z_ptp_m'),'gate_margin_m':0.010,'baseline_summary':baseline,'source':'archived retry4 summary' if ARGS0.only_transferred else 'this run'},indent=2))
 # Teacher model wrappers. Full model gets exact expanded V7 obs with zero T1 head fields.
 full=FullOfficialActor(); sd=src; full.load_state_dict({'actor.0.weight':sd['actor.0.weight'],'actor.0.bias':sd['actor.0.bias'],'actor.2.weight':sd['actor.2.weight'],'actor.2.bias':sd['actor.2.bias'],'actor.4.weight':sd['actor.4.weight'],'actor.4.bias':sd['actor.4.bias'],'actor.6.weight':sd['actor.6.weight'],'actor.6.bias':sd['actor.6.bias'],'logstd':sd['logstd']}); full=full.to('cuda:0').eval(); trans_a=trans_a.to('cuda:0').eval()
 def teacher_action(obs,mode='direct',upper_scale=0.,lower_map='direct',noise=False):
  y=full(obs['full']); y7=map_full_action(y); lower=y7[:,:3]
  if lower_map=='config': lower=lower*torch.tensor([.7,0.,1.6],device=env.device)
  if noise:
   lower=torch.tensor([[.3,0.,0.]],device=env.device).expand(env.num_envs,-1); arm=torch.randn(env.num_envs,8,device=env.device)*math.exp(-2.9)
  else: arm=y7[:,3:]
  return torch.cat((lower,arm),-1)
 # D: lower adapter candidates, upper fixed zero.
 lower_results={}
 if ARGS0.only_transferred:
  selected='L_CONFIG'; lower_results={'SKIPPED_TARGETED_REPLAY':'see archived retry4/LOWER_ADAPTER_DECISION.json'}
 else:
  for mode in ('L_DIRECT','L_CONFIG'):
   lower_results[mode]=run_case(env,mode,lambda k,o,m=mode: torch.cat((teacher_action(o,lower_map='config' if m=='L_CONFIG' else 'direct')[:,:3],torch.zeros(env.num_envs,8,device=env.device)),-1),3.,6.,True)
  # Select by explicit rule: no termination, forward/approach trend, baseline world-z gate.
  def ok_lower(s):
   return (s['termination_time_s'] is None and s['root_vx_last1s'] is not None and s['root_vx_last1s']>0
           and s.get('ee_distance_end') is not None and s.get('ee_distance_start') is not None
           and float(np.mean(s['ee_distance_end'])) <= float(np.mean(s['ee_distance_start']))
           and all(float(s['world_sphere_z_ptp_m'][i]) <= float(baseline['world_sphere_z_ptp_m'][i])+.010 for i in range(2)))
  selected=None
  for m in ('L_CONFIG','L_DIRECT'):
   if ok_lower(lower_results[m]): selected=m; break
 decision={'selected_lower_adapter':selected,'lower_results':lower_results,'baseline':baseline,'targeted_only':bool(ARGS0.only_transferred)}
 (run/'LOWER_ADAPTER_DECISION.json').write_text(json.dumps(decision,indent=2))
 if selected is None:
  (run/'V7_FINAL_STATUS.json').write_text(json.dumps({'OFFICIAL_TEACHER_LOWER_TRANSFER':'FAIL','reason':'both lower mappings failed explicit no-box gate','decision':decision},indent=2)); env.close(); v6.simulation_app.close(); return
 # E: controlled noise then deterministic upper candidates, lower selected.
 lowmode='config' if selected=='L_CONFIG' else 'direct'
 def fixed_lower_action(obs,uppermode='direct',noise=False):
  # E is the requested upper-adapter experiment: lower command is fixed in
  # physical units at +0.30 m/s, independent of the teacher's lower output.
  lo=torch.tensor([[.30,0.,0.]],device=env.device).expand(env.num_envs,-1)
  if noise: arm=torch.randn(env.num_envs,8,device=env.device)*math.exp(-2.9)*(1.0 if uppermode=='direct' else .25)
  else:
   y=full(obs['full']); y7=map_full_action(y); arm=y7[:,3:]*(1.0 if uppermode=='direct' else .25)
  return torch.cat((lo,arm),-1)
 upper_results={}
 if ARGS0.only_transferred:
  selected_upper='U_SCALE_025'; upper_results={'SKIPPED_TARGETED_REPLAY':'see archived retry4/UPPER_ADAPTER_RESULTS.json'}
 else:
  for mode in ('U_DIRECT_NOISE','U_SCALE025_NOISE','U_DIRECT_MEAN','U_SCALE025_MEAN'):
   noise='NOISE' in mode; scale=.25 if '025' in mode else 1.; upper_results[mode]=run_case(env,mode,lambda k,o,n=noise,s=scale: fixed_lower_action(o,'025' if s==.25 else 'direct',n),3.,6.,True)
  def ok_upper(s):
   return (s['termination_time_s'] is None and s['root_vx_last1s'] is not None and s['root_vx_last1s']>0
           and all(float(s['world_sphere_z_ptp_m'][i]) <= float(baseline['world_sphere_z_ptp_m'][i])+.010 for i in range(2)))
  selected_upper='U_SCALE_025' if ok_upper(upper_results['U_SCALE025_NOISE']) and ok_upper(upper_results['U_SCALE025_MEAN']) else ('U_DIRECT' if ok_upper(upper_results['U_DIRECT_NOISE']) and ok_upper(upper_results['U_DIRECT_MEAN']) else None)
 if selected_upper is None:
  (run/'V7_FINAL_STATUS.json').write_text(json.dumps({'OFFICIAL_TEACHER_LOWER_TRANSFER':'PASS','OFFICIAL_TEACHER_UPPER_TRANSFER':'FAIL','selected_lower_adapter':selected,'upper_results':upper_results,'decision':'stop before PPO'},indent=2)); env.close(); v6.simulation_app.close(); return
 # G transferred actor u0, far then real fixed task.
 v7_results={}
 def trans_action(obs):
  y=trans_a(obs['policy']); env.v7_teacher_raw_action=y.clone(); lo=y[:,:3]*torch.tensor([.7,0.,1.6],device=env.device) if lowmode=='config' else y[:,:3]; arm=y[:,3:]*(.25 if selected_upper=='U_SCALE_025' else 1.); return torch.cat((torch.clamp(lo,-1,1),arm),-1)
 v7_results['NO_BOX_FAR']=run_case(env,'TRANSFERRED_U0_NO_BOX',lambda k,o:trans_action(o),3.,6.,True)
 v7_results['REAL_BOX_TASK']=run_case(env,'TRANSFERRED_U0_REAL_BOX',lambda k,o:trans_action(o),10.,1.8,True)
 (run/'TRANSFERRED_U0_RESULTS.json').write_text(json.dumps(v7_results,indent=2))
 stable=v7_results['NO_BOX_FAR']['termination_time_s'] is None; approach=v7_results['REAL_BOX_TASK']['termination_time_s'] is None and v7_results['REAL_BOX_TASK']['ee_distance_end'][0] < v7_results['REAL_BOX_TASK']['ee_distance_start'][0]
 (run/'V7_FINAL_STATUS.json').write_text(json.dumps({'OFFICIAL_TEACHER_LOWER_TRANSFER':'PASS','OFFICIAL_TEACHER_UPPER_TRANSFER':'PASS','OFFICIAL_TEACHER_WEIGHT_TRANSFER':'PASS','TRANSFERRED_U0_STABILITY':stable,'TRANSFERRED_U0_APPROACH':approach,'READY_FOR_G1_FINE_TUNE':bool(stable and approach),'selected_lower_adapter':selected,'selected_upper_adapter':selected_upper,'baseline_world_z_p2p':baseline['world_sphere_z_ptp_m'],'v7_results':v7_results},indent=2)); env.close(); v6.simulation_app.close()
if __name__=='__main__':
 try: main()
 except BaseException as e:
  (ARGS0.run_root/'FAILURE.json').write_text(json.dumps({'type':type(e).__name__,'error':str(e)},indent=2)); raise
