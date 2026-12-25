#!/usr/bin/env python3
"""Deterministic V21 u0/u50/u100 visual and held-out-goal evaluation."""
from __future__ import annotations
import argparse, csv, json, math, sys
from pathlib import Path
import numpy as np
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/'src')); sys.path.insert(0,str(REPO/'scripts'))
from s2x_vofa_g1_v21_train import _load_v5,_bind_v21,_jsonable
from falcon_g1.vofa_v21_contract import V21Actor
from falcon_g1.vofa_v21_geometry import finite_face_metrics_torch

def write_json(p,x): Path(p).write_text(json.dumps(_jsonable(x),indent=2,sort_keys=True)+'\n')
def frame_img(env,mod,view,label):
 import cv2
 mod.set_cameras(env); env.sim.render()
 cam=env.front_camera if view=='front' else env.side_camera
 im=cam.data.output['rgb'][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im=cv2.cvtColor(im,cv2.COLOR_RGB2BGR)
 cv2.putText(im,f'V21 {label}',(12,26),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2)
 return im

def top_frame(points,goal,box,label):
 import cv2
 im=np.zeros((480,640,3),np.uint8); im[:]=(35,35,35)
 # fixed world range around task
 xmin,xmax=-.2,3.3; ymin,ymax=-1.6,1.6
 def xy(p): return (int((p[0]-xmin)/(xmax-xmin)*600+20),int((ymax-p[1])/(ymax-ymin)*440+20))
 # goal zone
 gx,gy=xy(goal); cv2.circle(im,(gx,gy),28,(0,0,220),2); cv2.putText(im,'goal',(gx+8,gy-8),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,255),1)
 for name,color in [('robot',(255,190,0)),('box',(0,180,255))]:
  arr=points[name]
  if len(arr)>1:
   pts=np.array([xy(a) for a in arr],np.int32); cv2.polylines(im,[pts],False,color,2)
  if arr: cv2.circle(im,xy(arr[-1]),6,color,-1)
 bx,by=xy(box); cv2.rectangle(im,(bx-30,by-15),(bx+30,by+15),(0,150,255),-1)
 cv2.putText(im,label,(12,24),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,255,255),2); return im

def eval_one(env,mod,actor,label,case_root,steps=500):
 import torch, cv2
 case_root.mkdir(parents=True,exist_ok=True)
 obs=env._get_observations(); rootpts=[]; boxpts=[]; goal=env.v21_goal_world[0,:2].detach().cpu().numpy().copy(); first_contact=None; first_bilat=None; illegal=False; longest=0.; run=0.; bilateral_frames=0; minerr=1e9; reset_im={}
 fw=cv2.VideoWriter(str(case_root/'GLOBAL_FRONT.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50,(640,480)); sw=cv2.VideoWriter(str(case_root/'GLOBAL_SIDE.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50,(640,480)); tw=cv2.VideoWriter(str(case_root/'GLOBAL_TOPDOWN.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50,(640,480))
 for k in range(steps):
  with torch.no_grad(): a=actor.deterministic(obs['policy'])
  nxt,r,term,trunc,_=env.step(a); t=(k+1)*.02
  root=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); box=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); rootpts.append(root); boxpts.append(box)
  m=env.latest_metrics; left=bool(m['left_contact'][0]); right=bool(m['right_contact'][0]); bil=left and right; ill=float(m['illegal_force'][0])>5.; illegal|=ill
  # latest_metrics.left/right_distance are produced by the authoritative
  # finite 3-D shared geometry function in the V21 binding.
  if left or right:
   if first_contact is None: first_contact=t
  if bil:
   bilateral_frames+=1; run+=.02; longest=max(longest,run)
   if first_bilat is None: first_bilat=t
  else: run=0.
  err=float(m['goal_distance'][0]); minerr=min(minerr,err)
  if k==0: reset_im['front']=frame_img(env,mod,'front',f'{label} reset'); reset_im['side']=frame_img(env,mod,'side',f'{label} reset')
  fi=frame_img(env,mod,'front',f'{label} t={t:.2f}'); si=frame_img(env,mod,'side',f'{label} t={t:.2f}')
  for im,w in ((fi,fw),(si,sw)): w.write(im)
  ti=top_frame({'robot':rootpts,'box':boxpts},goal,box,f'{label} t={t:.2f}'); tw.write(ti)
  if first_contact is not None and not (case_root/'FIRST_CONTACT_FRONT.png').exists(): cv2.imwrite(str(case_root/'FIRST_CONTACT_FRONT.png'),fi); cv2.imwrite(str(case_root/'FIRST_CONTACT_SIDE.png'),si)
  if first_bilat is not None and not (case_root/'FIRST_BILATERAL_FRONT.png').exists(): cv2.imwrite(str(case_root/'FIRST_BILATERAL_FRONT.png'),fi); cv2.imwrite(str(case_root/'FIRST_BILATERAL_SIDE.png'),si)
  obs=nxt
  if bool((term|trunc)[0]): break
 fw.release(); sw.release(); tw.release()
 if reset_im: cv2.imwrite(str(case_root/'RESET_FRONT.png'),reset_im['front']); cv2.imwrite(str(case_root/'RESET_SIDE.png'),reset_im['side'])
 finalbox=np.asarray(boxpts[-1]) if boxpts else np.asarray([1.8,0.]); finalerr=float(np.linalg.norm(goal-finalbox)); success=finalerr<=.05
 return {'label':label,'goal_xy':goal.tolist(),'initial_goal_error_m':float(np.linalg.norm(goal-np.asarray([1.8,0.]))),'final_goal_error_m':finalerr,'min_goal_error_m':minerr,'box_displacement_m':float(np.linalg.norm(finalbox-np.asarray([1.8,0.]))),'first_contact_s':first_contact,'first_bilateral_s':first_bilat,'bilateral_fraction':bilateral_frames/max(1,len(rootpts)),'longest_bilateral_s':longest,'illegal':illegal,'terminated_or_timeout_s':len(rootpts)*.02,'success':success,'root_path':rootpts,'box_path':boxpts}

def main():
 p=argparse.ArgumentParser(); p.add_argument('--run-root',type=Path,required=True); p.add_argument('--train-root',type=Path,required=True); p.add_argument('--seed',type=int,default=4242); p.add_argument('--episodes',type=int,default=10); args=p.parse_args(); args.run_root.mkdir(parents=True,exist_ok=True)
 import torch, cv2
 mod,env=_load_v5(args.seed,1,args.run_root,scene_mode='eval'); env=_bind_v21(env,mod,all_templates=True,seed=args.seed)
 summaries=[]
 for cklabel,ckfile in [('u0',args.train_root/'checkpoint_update_0000.pt'),('u50',args.train_root/'checkpoint_update_0100.pt'),('u100',args.train_root/'checkpoint_update_0100.pt')]:
  # u50 is not available in this pilot; use the nearest final checkpoint only
  if cklabel=='u50': ckfile=args.train_root/'checkpoint_update_0040.pt'
  if not ckfile.exists(): continue
  actor=V21Actor().to(env.device); actor.load_state_dict(torch.load(ckfile,map_location=env.device,weights_only=False)['actor']); actor.eval()
  for ep in range(args.episodes):
   env.reset(seed=args.seed+ep+1000*({'u0':0,'u50':50,'u100':100}[cklabel])); root= args.run_root/cklabel/f'episode_{ep:02d}'
   s=eval_one(env,mod,actor,f'{cklabel}/ep{ep:02d}',root,steps=500); s['checkpoint']=str(ckfile); s['episode']=ep; summaries.append(s)
 # compact CSV
 fields=['checkpoint','label','episode','initial_goal_error_m','final_goal_error_m','min_goal_error_m','box_displacement_m','first_contact_s','first_bilateral_s','bilateral_fraction','longest_bilateral_s','illegal','terminated_or_timeout_s','success']
 with (args.run_root/'evaluation_metrics.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); [w.writerow({k:s.get(k) for k in fields}) for s in summaries]
 agg=[]
 for lab in ('u0','u50','u100'):
  ss=[s for s in summaries if s['label'].startswith(lab)]
  if ss: agg.append({'checkpoint':lab,'episodes':len(ss),'success_rate':float(np.mean([s['success'] for s in ss])),'median_final_goal_error_m':float(np.median([s['final_goal_error_m'] for s in ss])),'median_box_displacement_m':float(np.median([s['box_displacement_m'] for s in ss])),'median_bilateral_fraction':float(np.median([s['bilateral_fraction'] for s in ss])),'max_longest_bilateral_s':float(max(s['longest_bilateral_s'] for s in ss))})
 write_json(args.run_root/'EVALUATION_SUMMARY.json',{'summary':agg,'episodes':summaries,'deterministic_mean':True,'heldout_episodes':args.episodes})
 env.close(); mod.simulation_app.close()
if __name__=='__main__': main()
