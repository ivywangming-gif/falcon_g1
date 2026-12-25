#!/usr/bin/env python3
"""Real Isaac Lab RGB core reel/canary for CP1.14Z."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, time, traceback
from collections import deque
from pathlib import Path
import numpy as np

REPO=Path('/root/autodl-tmp/robotics/falcon-g1-access-push'); FALCON=Path('/root/autodl-tmp/robotics/falcon_sandbox/FALCON')
PARENT=REPO/'runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt'; PARENT_SHA='c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5'
ONNX=FALCON/'sim2real/models/falcon/g1_29dof.onnx'; ONNX_SHA='8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0'
SEGMENTS=[('stand',(0.0,0.0,0.0)),('vx_pos_0.1',(0.1,0.0,0.0)),('vx_neg_0.1',(-0.1,0.0,0.0)),('yaw_pos_0.1',(0.0,0.0,0.1)),('yaw_neg_0.1',(0.0,0.0,-0.1))]

def sha256(p):
 h=hashlib.sha256();
 with Path(p).open('rb') as f:
  for c in iter(lambda:f.read(1024*1024),b''): h.update(c)
 return h.hexdigest()
def atomic(path,payload):
 path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_name(path.name+f'.tmp.{os.getpid()}'); tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+'\n'); os.replace(tmp,path)

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--output',type=Path,required=True); ap.add_argument('--report',type=Path,required=True); ap.add_argument('--policy',choices=('teacher','parent','adapter'),required=True); ap.add_argument('--checkpoint',type=Path,required=True); ap.add_argument('--duration',type=float,default=6.0); ap.add_argument('--canary',action='store_true'); ap.add_argument('--num-envs',type=int,default=1); a=ap.parse_args()
 result={'status':'FAILED','result_complete':False,'video_path':str(a.output.resolve()),'report_path':str(a.report.resolve()),'policy':a.policy,'checkpoint':str(a.checkpoint.resolve()),'checkpoint_sha256':sha256(a.checkpoint),'training_started':False,'box_used':False,'force_enabled':False,'camera_config':'CP1.14Z fixed 640x360 pinhole at [3,3,1.8] target [0,0,0.65]'}
 app=None; writer=None
 try:
  if a.policy=='parent' and sha256(a.checkpoint)!=PARENT_SHA: raise ValueError('PARENT_SHA_MISMATCH')
  os.environ.setdefault('PYTHONPATH',f'{REPO}/scripts:{REPO}/src:{FALCON}')
  from isaaclab.app import AppLauncher
  import argparse as _argparse
  lp=_argparse.ArgumentParser(add_help=False); AppLauncher.add_app_launcher_args(lp); la,_=lp.parse_known_args([]); la.num_envs=a.num_envs; la.seed=35; la.headless=True; la.enable_cameras=True; la.env_spacing=5
  app=AppLauncher(la).app
  import cp1_13r_bootstrap as _compat  # noqa: F401
  import hydra, torch, cv2
  from hydra.utils import instantiate
  from omegaconf import OmegaConf
  from humanoidverse.utils.helpers import pre_process_config
  from falcon_g1.cp1_14_native import CP114NativePPO, load_official_actor, DEFAULT_OFFICIAL_ONNX
  from falcon_g1.cp1_14z_family import CP114ZFamilyPPO
  OmegaConf.register_new_resolver('len',lambda x:len(x),replace=True)
  with hydra.initialize_config_dir(version_base='1.1',config_dir=str(FALCON/'humanoidverse/config')):
   cfg=hydra.compose(config_name='base',overrides=['+exp=decoupled_locomotion_stand_height_waist_wbc_diff_force_ma_ppo_ma_env','+simulator=isaacsim','+domain_rand=domain_rand_rl_gym','+robot=g1/g1_29dof_waist_fakehand','+terrain=terrain_locomotion_plane','+obs=dec_loco/g1_29dof_obs_diff_force_history_wolinvel_ma','+rewards=dec_loco/reward_dec_loco_stand_height_ma_diff_force',f'num_envs={a.num_envs}','headless=true',f'robot.asset.usd_file={REPO}/.cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd','+env.config.cp1_13_phase_a_no_force=true','+env.config.cp1_13_curriculum_level=0','+env.config.cp1_14_native_precision=true','env.config.apply_force_in_physics_step=false','env.config.random_force_prob=0.0','env.config.update_apply_force_phase=false','env.config.locomotion_command_resampling_time=6.0','+env.config.episode_length_s=20.0','domain_rand.push_robots=false','domain_rand.randomize_base_com=false','domain_rand.randomize_link_mass=false','domain_rand.randomize_pd_gain=false','domain_rand.randomize_friction=false','domain_rand.randomize_base_mass=false','domain_rand.randomize_torque_rfi=false','domain_rand.randomize_rfi_lim=false','domain_rand.randomize_ctrl_delay=false','rewards.force_scale_curriculum=false','checkpoint=null'])
  target='falcon_g1.cp1_14_native.CP114NativePrecisionTask'
  # The task target is inherited from the native backend; only simulator is replaced by the camera-owning subclass.
  OmegaConf.update(cfg,'simulator._target_','falcon_g1.cp1_14z_video.CP114ZVideoIsaacSim',force_add=True)
  OmegaConf.update(cfg,'env._target_','falcon_g1.cp1_13_falcon_backend.CP114NativePrecisionTask',force_add=True)
  OmegaConf.update(cfg,'algo._target_','falcon_g1.cp1_14_native.CP114NativePPO' if a.policy=='parent' else 'falcon_g1.cp1_14zd_family.CP114ZDTeacherAnchoredPPO',force_add=True)
  OmegaConf.update(cfg,'env.config.cp1_13_precision_reward',{'precision_twist':1.0,'cross_axis':0.5,'integrated_error':0.25,'wrong_sign':0.5,'stand':1.0},force_add=True); pre_process_config(cfg); os.chdir(FALCON)
  env=instantiate(config=cfg.env,device='cuda:0'); algo=None
  if a.policy=='teacher':
   official=load_official_actor(DEFAULT_OFFICIAL_ONNX).to('cuda:0').eval().requires_grad_(False); lower_actor=official.lower_body; upper_actor=official.upper_body; checkpoint_update=0
  else:
   algo=instantiate(device='cuda:0',env=env,config=cfg.algo,log_dir=None); algo.setup(); algo.load(a.checkpoint); lower_actor=algo.actors['lower_body']; upper_actor=algo.actors['upper_body']; checkpoint_update=int(algo.current_learning_iteration)
  camera=env.simulator.cp114z_camera
  try: camera.initialize()
  except Exception: pass
  camera.set_world_poses_from_view(torch.tensor([[3.0,3.0,1.8]],device='cuda:0'),torch.tensor([[0.0,0.0,0.65]],device='cuda:0'))
  fps=float(round(1.0/float(env.dt))); a.output.resolve().parent.mkdir(parents=True,exist_ok=True); writer=cv2.VideoWriter(str(a.output.resolve()),cv2.VideoWriter_fourcc(*'mp4v'),fps,(640,360));
  if not writer.isOpened(): raise RuntimeError('VIDEO_WRITER_OPEN_FAILED')
  result['checkpoint_update']=checkpoint_update
  segments=[(name,cmd,4.0 if name=='stand' else a.duration) for name,cmd in SEGMENTS]
  if a.canary: segments=segments[:1]
  total_frames=0; frame_means=[]; frame_vars=[]; rows=[]; window_actual=deque(maxlen=max(1,int(round(0.5/float(env.dt)))))
  with torch.inference_mode():
   for name,cmd,duration in segments:
    window_actual.clear(); env.set_is_evaluating(command=cmd); obs={k:v.to('cuda:0') for k,v in env.reset_all().items()}; steps=int(round((duration+1.0)/float(env.dt))); command_steps=int(round(duration/float(env.dt)))
    for step in range(steps):
     lower=lower_actor(obs['actor_obs'][:,:575]) if a.policy=='teacher' else lower_actor.act_inference(obs['actor_obs_lower']); upper=upper_actor(obs['actor_obs'][:,:575]) if a.policy=='teacher' else upper_actor.act_inference(obs['actor_obs']); obs,_,_,_=env.step({'actions':torch.cat((lower,upper),dim=1)}); obs={k:v.to('cuda:0') for k,v in obs.items()}
     try: env.simulator.sim.render()
     except Exception: pass
     try: camera.update(float(env.dt))
     except Exception: pass
     rgb=camera.data.output['rgb'][0].detach().cpu().numpy(); bgr=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR); actual=torch.cat((env.base_lin_vel[0,:2],env.base_ang_vel[0,2:3])).detach().cpu().numpy(); window_actual.append(actual); window_mean=np.mean(np.stack(window_actual),axis=0)
     if step>=steps-command_steps:
      elapsed=(step-(steps-command_steps))*float(env.dt); cv2.putText(bgr,f'FALCON G1 | {a.policy} | {a.checkpoint.stem} | update={checkpoint_update}',(12,26),cv2.FONT_HERSHEY_SIMPLEX,.55,(240,240,240),2,cv2.LINE_AA); cv2.putText(bgr,f'{name} cmd vx={cmd[0]:+.2f} vy={cmd[1]:+.2f} wz={cmd[2]:+.2f}',(12,52),cv2.FONT_HERSHEY_SIMPLEX,.5,(80,230,255),2,cv2.LINE_AA); cv2.putText(bgr,f'actual vx={actual[0]:+.2f} vy={actual[1]:+.2f} wz={actual[2]:+.2f}',(12,78),cv2.FONT_HERSHEY_SIMPLEX,.48,(255,255,255),1,cv2.LINE_AA); cv2.putText(bgr,f'0.5s mean vx={window_mean[0]:+.2f} vy={window_mean[1]:+.2f} wz={window_mean[2]:+.2f} t={elapsed:.2f}s',(12,101),cv2.FONT_HERSHEY_SIMPLEX,.42,(180,255,180),1,cv2.LINE_AA); writer.write(bgr); total_frames+=1; frame_means.append(float(bgr.mean())); frame_vars.append(float(bgr.var())); rows.append({'segment':name,'step':step,'elapsed_s':elapsed,'actual':actual.tolist(),'window_mean':window_mean.tolist()})
  writer.release(); writer=None
  cap=cv2.VideoCapture(str(a.output.resolve())); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); ok0,f0=cap.read(); cap.set(cv2.CAP_PROP_POS_FRAMES,max(count//2,0)); okm,fm=cap.read(); cap.set(cv2.CAP_PROP_POS_FRAMES,max(count-1,0)); ok1,f1=cap.read(); cap.release()
  result.update({'status':'PASS','result_complete':True,'frame_count':count,'width':width,'height':height,'fps':fps,'codec':'mp4v','duration_s':count/fps,'decode_first_frame':bool(ok0),'decode_middle_frame':bool(okm),'decode_last_frame':bool(ok1),'mean_pixel':float(np.mean(frame_means)),'frame_variance':float(np.mean(frame_vars)),'center_mean_pixel':float(np.mean(f0[height//4:3*height//4,width//4:3*width//4])) if ok0 else 0.0,'segments':[x[0] for x in segments],'commands':[list(x[1]) for x in segments],'camera_config_sha':hashlib.sha256(result['camera_config'].encode()).hexdigest(),'render_config_sha':hashlib.sha256(f'isaac_rgb_640x360_{fps}'.encode()).hexdigest()})
  if not (count>10 and width>=640 and height>=360 and ok0 and okm and ok1 and result['mean_pixel']>2.0 and result['center_mean_pixel']>2.0 and result['frame_variance']>1.0): raise RuntimeError('VIDEO_CONTENT_CONTRACT_FAILED')
 except Exception as exc:
  result.update({'error':type(exc).__name__+': '+str(exc),'traceback':traceback.format_exc()})
 finally:
  if writer is not None: writer.release()
  atomic(a.report,result)
  os._exit(0 if result.get('result_complete') else 1)
if __name__=='__main__': main()
