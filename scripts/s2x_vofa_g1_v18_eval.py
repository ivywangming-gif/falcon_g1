#!/usr/bin/env python3
"""Deterministic V18 checkpoint evaluation (no training)."""
from __future__ import annotations
import argparse,csv,json,math,importlib.util,sys,types
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
V18=HERE/'s2x_vofa_g1_v18_restore_and_curriculum.py'
def load(p,n):
 s=importlib.util.spec_from_file_location(n,p);m=importlib.util.module_from_spec(s);sys.modules[n]=m;s.loader.exec_module(m);return m
def clean(x):
 if hasattr(x,'detach'):return clean(x.detach().cpu().tolist())
 if isinstance(x,np.ndarray):return clean(x.tolist())
 if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)):return [clean(v) for v in x]
 if isinstance(x,(float,np.floating)):return float(x) if math.isfinite(float(x)) else None
 if isinstance(x,(int,np.integer,bool)) or x is None or isinstance(x,str):return x
 return str(x)
def write(p,x):p.parent.mkdir(parents=True,exist_ok=True);p.write_text(json.dumps(clean(x),indent=2,sort_keys=True)+'\n')
def event_png(imgs,out,label):
 import cv2
 for nm,im in zip(('FRONT','SIDE','TOPDOWN'),imgs):cv2.imwrite(str(out/f'{label}_{nm}.png'),im)
def run(args):
 import torch,cv2
 root=args.run_root.resolve(); out=root/f'evaluations'/args.label; out.mkdir(parents=True,exist_ok=True)
 m=load(V18,'v18_eval_mod'); ns=types.SimpleNamespace(num_envs=1,seed=args.seed,candidate='v11a',gap=args.gap,friction=args.friction); v16,paper,v9,v13,v6,env=m.build(ns,root/'lowlevel','eval')
 cp=torch.load(args.checkpoint.resolve(),map_location=env.device,weights_only=False); actor=m.actor_model().to(env.device); actor.load_state_dict(cp['actor'],strict=True);actor.eval();obs,_=env.reset(seed=args.seed)
 goal=env.v9_goal[0,:2].detach().cpu().numpy().copy(); robot=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); box=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); rt=[robot.tolist()];bt=[box.tolist()]; prev_box=box.copy(); prev_robot=robot.copy(); prev_ep=float(env.episode_length_buf[0]); reset_detected=None
 writers=[cv2.VideoWriter(str(out/f'GLOBAL_{x}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)) for x in ('FRONT','SIDE','TOPDOWN')]
 rows=[]; fl=fr=fb=fi=success=None;bilrun=longest=0.; term=None; first_png=False; first_bil_png=False; first_il_png=False; initial_gd=None
 for k in range(int(args.seconds/.02)):
  with torch.no_grad():raw=actor.deterministic(obs['policy']); nxt,reward,te,tr,_=env.step(m.full_action(raw,env.device))
  t=(k+1)*.02;met=env.latest_metrics;l=bool(met['left_contact'][0]);r=bool(met['right_contact'][0]);bil=l and r;ill=float(met['illegal_force'][0])>v6.ILLEGAL_TERMINATION_FORCE_N
  robot=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy();box=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); ep=float(env.episode_length_buf[0]); reset_jump=(float(np.linalg.norm(box-prev_box))>.05) or (float(np.linalg.norm(robot-prev_robot))>.25) or (ep+1e-6<prev_ep); imgs=paper._eval_images(env,v6,f'V18 {args.label} t={t:.2f}',goal,robot,box,rt,bt);
  if reset_jump:
   reset_detected={'time_s':t,'previous_box_xy':prev_box.tolist(),'reset_box_xy':box.tolist(),'previous_episode_buf':prev_ep,'episode_buf':ep}; event_png(imgs,out,'RESET_DETECTED'); break
  rt.append(robot.tolist());bt.append(box.tolist());gd=float(met['goal_distance'][0]); prev_box=box.copy(); prev_robot=robot.copy(); prev_ep=ep;
  if initial_gd is None:initial_gd=gd
  if l and fl is None:fl=t
  if r and fr is None:fr=t
  if bil and fb is None:fb=t
  if bil:bilrun+=.02;longest=max(longest,bilrun)
  else:bilrun=0.
  if ill and fi is None:fi=t
  if gd<=.30:
   if success is None:success=t
  else: success=None if success is None else success
  imgs=paper._eval_images(env,v6,f'V18 {args.label} t={t:.2f}',goal,robot,box,rt,bt)
  for w,im in zip(writers,imgs):w.write(im)
  if fl is not None and not first_png:event_png(imgs,out,'FIRST_CONTACT');first_png=True
  if fb is not None and not first_bil_png:event_png(imgs,out,'FIRST_BILATERAL');first_bil_png=True
  if fi is not None and not first_il_png:event_png(imgs,out,'FIRST_ILLEGAL');first_il_png=True
  rows.append({'time_s':t,'raw_vx':float(raw[0,0]),'physical_vx':float(.7*raw[0,0]),'root_vx':float(met['root_vx'][0]),'box_vx':float(met['box_vx'][0]),'goal_distance':gd,'ee_distance':float(.5*(met['left_distance'][0]+met['right_distance'][0])),'left_contact':l,'right_contact':r,'bilateral':bil,'left_force':float(met['left_force'][0]),'right_force':float(met['right_force'][0]),'illegal':ill,'box_x':float(box[0]),'box_y':float(box[1]),'reward':float(reward[0])})
  obs=nxt
  done=bool((te|tr)[0])
  if done:
   term=t;event_png(imgs,out,'TERMINATION');break
  if success is not None and t-success>=2.0:
   event_png(imgs,out,'SUCCESS');break
 for w in writers:w.release()
 with (out/'metrics.csv').open('w',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 valid=rows;result={'label':args.label,'checkpoint':str(args.checkpoint),'deterministic_mean':True,'duration_s':rows[-1]['time_s'],'initial_goal_distance_m':initial_gd,'final_goal_distance_m':rows[-1]['goal_distance'],'goal_progress_m':initial_gd-rows[-1]['goal_distance'],'first_left_contact_s':fl,'first_right_contact_s':fr,'first_bilateral_s':fb,'longest_bilateral_s':longest,'first_illegal_s':fi,'goal_success':success is not None,'termination_s':term,'reset_detected':reset_detected,'root_vx_last5s':float(np.mean([x['root_vx'] for x in valid[-250:]])),'box_vx_last5s':float(np.mean([x['box_vx'] for x in valid[-250:]])),'box_displacement_m':float(valid[-1]['box_x']-valid[0]['box_x']),'max_left_force_N':max(x['left_force'] for x in rows),'max_right_force_N':max(x['right_force'] for x in rows),'videos':{x.lower():str(out/f'GLOBAL_{x}.mp4') for x in ('FRONT','SIDE','TOPDOWN')},'metrics':str(out/'metrics.csv')}
 write(out/'summary.json',result);print(json.dumps(result,indent=2),flush=True);env.close();v6.simulation_app.close()
if __name__=='__main__':
 ap=argparse.ArgumentParser();ap.add_argument('--run-root',type=Path,required=True);ap.add_argument('--checkpoint',type=Path,required=True);ap.add_argument('--label',required=True);ap.add_argument('--gap',type=float,default=.25);ap.add_argument('--friction',type=float,default=.15);ap.add_argument('--seconds',type=float,default=30.);ap.add_argument('--seed',type=int,default=42);run(ap.parse_args())
