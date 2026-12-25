#!/usr/bin/env python3
"""Deterministic mean evaluation for V14 C0 checkpoints."""
from __future__ import annotations
import argparse, csv, importlib.util, json, math, sys, types
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def load(p,n):
 sp=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(sp); sys.modules[n]=m; sp.loader.exec_module(m); return m
def main():
 import torch, cv2
 ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,required=True); ap.add_argument('--checkpoint-root',type=Path,required=True); ap.add_argument('--seconds',type=float,default=30.); ap.add_argument('--seed',type=int,default=42); a=ap.parse_args(); root=a.run_root.resolve(); root.mkdir(parents=True,exist_ok=True)
 train=load(HERE/'s2x_vofa_g1_v14_c0_goal_push.py','v14eval_train'); paper=load(HERE/'s2x_vofa_g1_v9_paper_teacher.py','v14eval_paper'); v9=paper.load_v9(); v13=load(HERE/'s2x_vofa_g1_v13_contact_transition.py','v14eval_v13'); v12=v13.load_v12(); v11=v12.load_v11(); v10=v11.load_v10(); ns=types.SimpleNamespace(num_envs=1,seed=a.seed,candidate='v11a'); v6=paper.import_v6_for_sim(ns,root,'eval'); env=train.install_c0(paper.install_v9_env(v6.build_env(1,'eval'),v6,ns,v9),v9,v6,v13,ns)
 cases={f'u{u}':a.checkpoint_root/f'checkpoint_update_{u:04d}.pt' for u in (0,10,20)}; allsum={}
 def img(label,goal,robot,box,tr,tb): return v9paper._eval_images(env,v6,label,goal,robot,box,tr,tb)
 v9paper=paper
 try:
  for name,cp in cases.items():
   p=torch.load(cp.resolve(),map_location=env.device,weights_only=False); actor=v13.make_stage_b_actor(v9).to(env.device); actor.load_state_dict(p['actor'],strict=True); actor.eval(); out=root/'evaluation'/name; out.mkdir(parents=True,exist_ok=True); obs,_=env.reset(seed=a.seed); goal=env.v9_goal[0,:2].detach().cpu().numpy().copy(); rb=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); bb=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); writers=[cv2.VideoWriter(str(out/f'GLOBAL_{s}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)) for s in ('FRONT','SIDE','TOPDOWN')]; rows=[]; tr=[rb]; tb=[bb]; first=None; bilfirst=None; success=False; successrun=0.; longest=0.; cur=0.; term=None
   for k in range(int(round(a.seconds/.02))):
    with torch.no_grad(): ac=actor.deterministic(obs['policy']); nxt,r,termv,trunc,_=env.step(ac)
    done=bool((termv|trunc)[0]); t=(k+1)*.02; met=env.latest_metrics; l=bool(met['left_contact'][0]); rr=bool(met['right_contact'][0]); bil=l and rr; illegal=float(met['illegal_force'][0])>v6.ILLEGAL_TERMINATION_FORCE_N; robot=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); box=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); tr.append(robot); tb.append(box); gd=float(met['goal_distance'][0]); purpose=bool(met.get('c0_purposeful',torch.zeros(1,dtype=torch.bool))[0]);
    if (l or rr) and first is None: first=t
    if bil and bilfirst is None: bilfirst=t
    if bil: cur+=.02; longest=max(longest,cur)
    else: cur=0.
    successrun=successrun+.02 if gd<=.30 else 0.; success=success or successrun>=2.
    images=v9paper._eval_images(env,v6,f'V14 C0 {name} t={t:.2f}',goal,robot,box,tr,tb)
    if first is not None and abs(first-t)<1e-9:
      for suf,im in zip(('FRONT','SIDE','TOPDOWN'),images): cv2.imwrite(str(out/f'FIRST_CONTACT_{suf}.png'),im)
    if bilfirst is not None and abs(bilfirst-t)<1e-9:
      for suf,im in zip(('FRONT','SIDE','TOPDOWN'),images): cv2.imwrite(str(out/f'FIRST_BILATERAL_{suf}.png'),im)
    if done:
      term=t
      for suf,im in zip(('FRONT','SIDE','TOPDOWN'),images): cv2.imwrite(str(out/f'TERMINATION_{suf}.png'),im)
    for w,im in zip(writers,images): w.write(im)
    rows.append({'step':k,'time_s':t,'goal_distance':gd,'root_vx':float(met['root_vx'][0]),'box_vx':float(met['box_vx'][0]),'left_contact':l,'right_contact':rr,'bilateral':bil,'purposeful':purpose,'illegal':illegal,'physical_vx':float(env.command[0,0]),'physical_wz':float(env.command[0,2]),'reach_raw':float(env.latest_terms['reach_raw'][0]),'goal_progress':float(met.get('c0_goal_progress',torch.zeros(1))[0])})
    obs=nxt
    if done: break
   for w in writers:w.release()
   with (out/'metrics.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
   last=rows[-250:]; allsum[name]={'duration_s':rows[-1]['time_s'] if rows else 0.,'first_contact_s':first,'first_bilateral_s':bilfirst,'bilateral_fraction':float(np.mean([r['bilateral'] for r in rows])) if rows else 0.,'longest_bilateral_s':longest,'purposeful_contact_rate':float(np.mean([r['purposeful'] for r in rows])) if rows else 0.,'goal_reduction_m':float(rows[0]['goal_distance']-rows[-1]['goal_distance']) if rows else 0.,'final_goal_distance_m':rows[-1]['goal_distance'] if rows else None,'success':success,'fall_or_termination':term,'last5s_root_vx':float(np.mean([r['root_vx'] for r in last])) if last else None,'last5s_box_vx':float(np.mean([r['box_vx'] for r in last])) if last else None,'video_front':str(out/'GLOBAL_FRONT.mp4'),'video_side':str(out/'GLOBAL_SIDE.mp4'),'video_topdown':str(out/'GLOBAL_TOPDOWN.mp4')}
  (root/'V14_C0_EVALUATION_SUMMARY.json').write_text(json.dumps({'deterministic_mean':True,'seconds_cap':a.seconds,'cases':allsum},indent=2)+'\n'); print(json.dumps(allsum,indent=2),flush=True)
 finally:
  try: env.close()
  finally: v6.simulation_app.close()
if __name__=='__main__': main()
