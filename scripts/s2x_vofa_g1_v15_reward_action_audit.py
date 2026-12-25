#!/usr/bin/env python3
"""V15 no-training reward/action audit and fixed-vx landscape probe."""
from __future__ import annotations
import argparse, csv, importlib.util, json, math, sys, types
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
def load(p,n):
 sp=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(sp); sys.modules[n]=m; sp.loader.exec_module(m); return m
def main():
 import torch, cv2, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
 ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,required=True); ap.add_argument('--c0-root',type=Path,required=True); ap.add_argument('--oracle-root',type=Path,required=True); ap.add_argument('--seconds',type=float,default=2.); ap.add_argument('--seed',type=int,default=42); a=ap.parse_args(); out=a.run_root.resolve(); out.mkdir(parents=True,exist_ok=True)
 paper=load(HERE/'s2x_vofa_g1_v9_paper_teacher.py','v15paper'); v9=paper.load_v9(); v13=load(HERE/'s2x_vofa_g1_v13_contact_transition.py','v15v13'); train=load(HERE/'s2x_vofa_g1_v14_c0_goal_push.py','v15c0'); v12=v13.load_v12(); v11=v12.load_v11(); v10=v11.load_v10(); ns=types.SimpleNamespace(num_envs=1,seed=a.seed,candidate='v11a'); v6=paper.import_v6_for_sim(ns,out,'eval'); env=train.install_c0(paper.install_v9_env(v6.build_env(1,'eval'),v6,ns,v9),v9,v6,v13,ns)
 try:
  fixed=[]; videos={}
  for vx in (-.20,0.,.10,.20,.30):
   label=('M' if vx<0 else 'Z' if vx==0 else 'P')+str(abs(vx)).replace('.','p'); od=out/'vx_probe'/label; od.mkdir(parents=True,exist_ok=True); obs,_=env.reset(seed=a.seed); goal=env.v9_goal[0,:2].detach().cpu().numpy().copy(); rb=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); bb=env.box.data.root_pos_w[0,:2].detach().cpu().numpy().copy(); tr=[rb.tolist()]; tb=[bb.tolist()]; rows=[]; writers=[cv2.VideoWriter(str(od/f'GLOBAL_{s}.mp4'),cv2.VideoWriter_fourcc(*'mp4v'),50.,(640,480)) for s in ('FRONT','SIDE','TOPDOWN')]
   raw=torch.zeros((1,11),device=env.device); raw[0,0]=vx/.70
   for k in range(int(round(a.seconds/.02))):
    with torch.no_grad(): nxt,r,term,trunc,_=env.step(raw)
    met=env.latest_metrics; sph=env._sphere_centers()[0].detach().cpu().numpy(); box=env.box.data.root_pos_w[0].detach().cpu().numpy(); robot=env.robot.data.root_pos_w[0,:2].detach().cpu().numpy(); tr.append(robot.tolist()); tb.append(box[:2].tolist()); l=float(met['left_distance'][0]); rr=float(met['right_distance'][0]); images=paper._eval_images(env,v6,f'V15 vx={vx:+.2f}',goal,robot,box[:2],tr,tb)
    for w,im in zip(writers,images): w.write(im)
    rows.append({'step':k,'time_s':(k+1)*.02,'requested_vx':vx,'actual_cmd_vx':float(env.command[0,0]),'root_vx':float(met['root_vx'][0]),'root_x':float(robot[0]),'box_x':float(box[0]),'box_y':float(box[1]),'left_ee_distance':l,'right_ee_distance':rr,'harmonic_reach':float(met.get('left_distance',torch.tensor([0]))[0]*0+env.latest_terms['reach_raw'][0]),'reach_raw':float(env.latest_terms['reach_raw'][0]),'push_raw':float(env.latest_terms['push_raw'][0]),'alignment_raw':float(env.latest_terms['alignment_raw'][0]),'smooth_penalty':float(env.latest_terms['command_smoothness_penalty'][0]),'balance_penalty':float(env.latest_terms['object_balance_penalty'][0]),'upper_penalty':float(env.latest_terms['upper_action_penalty'][0]),'contact_goal_progress':float(env.latest_terms.get('contact_goal_progress_raw',torch.tensor([0.]))[0]),'total_reward_per_s':float(r[0]/.02),'left_contact':bool(met['left_contact'][0]),'right_contact':bool(met['right_contact'][0])}); obs=nxt
   for w in writers:w.release()
   with (od/'metrics.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
   fixed.append({'vx':vx,'actual_cmd_vx':float(np.mean([r['actual_cmd_vx'] for r in rows])),'root_vx_mean':float(np.mean([r['root_vx'] for r in rows])),'root_displacement':float(rows[-1]['root_x']-rows[0]['root_x']),'ee_distance_change':float(.5*(rows[-1]['left_ee_distance']+rows[-1]['right_ee_distance'])-.5*(rows[0]['left_ee_distance']+rows[0]['right_ee_distance'])),'reach_change':float(rows[-1]['reach_raw']-rows[0]['reach_raw']),'mean_total_reward_per_s':float(np.mean([r['total_reward_per_s'] for r in rows])),'discounted_return':float(sum((.995**i)*r['total_reward_per_s']*.02 for i,r in enumerate(rows))),'contact_fraction':float(np.mean([r['left_contact'] or r['right_contact'] for r in rows])),'front_video':str(od/'GLOBAL_FRONT.mp4'),'side_video':str(od/'GLOBAL_SIDE.mp4'),'topdown_video':str(od/'GLOBAL_TOPDOWN.mp4')})
  with (out/'VX_PROBE_SUMMARY.csv').open('w',newline='') as f: w=csv.DictWriter(f,fieldnames=list(fixed[0])); w.writeheader(); w.writerows(fixed)
  fig,ax=plt.subplots(1,2,figsize=(11,4));
  for x in fixed: ax[0].scatter(x['vx'],x['root_displacement'],label=f"{x['vx']:+.2f}"); ax[1].scatter(x['vx'],x['mean_total_reward_per_s'],label=f"{x['vx']:+.2f}")
  ax[0].axhline(0,color='k',lw=.5); ax[0].set(xlabel='requested vx (m/s)',ylabel='root displacement (m)',title='Physical sign probe'); ax[1].set(xlabel='requested vx (m/s)',ylabel='mean C0 reward/s',title='Reward landscape'); ax[0].legend(); fig.tight_layout(); fig.savefig(out/'reward_action_landscape.png',dpi=160); plt.close(fig)
  # Offline return decomposition: successful oracle FRONT is measured from
  # its recorded canonical terms; backward is C0 u20 deterministic trace.
  def dec(path, oracle=False):
   rs=list(csv.DictReader(open(path))); outrows=[]
   prev=[0.,0.,0.]; total=0.; disc=0.; sums={k:0. for k in ('reach','push','align','smooth','balance','upper','total')}
   for i,r in enumerate(rs):
    if oracle:
     vx=float(r['physical_vx']); wz=float(r['physical_wz']); up=0.; reach=float(r['reach_raw']); push=float(r['push_raw']); align=float(r['alignment_raw']);
    else:
     vx=float(r.get('physical_vx',0.)); wz=float(r.get('physical_wz',0.)); up=0.; reach=float(r.get('reach_raw',0.)); gd=float(r['goal_distance']); push=math.exp(-(gd*gd)/100.); align=float(r.get('alignment_raw',0.))
    rate=2*((vx-prev[0])**2+(wz-prev[2])**2); smooth=-.2*rate; balance=0.; upper=0.; weighted=1.25*reach+2.5*push+2.*align+smooth+balance+upper; total+=weighted*.02; disc+=(.995**i)*weighted*.02
    for k,v in (('reach',1.25*reach),('push',2.5*push),('align',2.*align),('smooth',smooth),('balance',balance),('upper',upper),('total',weighted)): sums[k]+=v*.02
    prev=[vx,0.,wz]
   return {'steps':len(rs),'undiscounted_return':total,'discounted_return':disc,'weighted_contributions':sums,'alignment_available':oracle or any('alignment_raw' in r for r in rs)}
  oracle_ret=dec(a.oracle_root/'FRONT/metrics.csv',True); back_ret=dec(a.c0_root/'evaluation/evaluation/u20/metrics.csv',False); write=lambda p,d:p.write_text(json.dumps(d,indent=2,sort_keys=True)+'\n'); write(out/'RETURN_AUDIT.json',{'successful_oracle_FRONT':oracle_ret,'failed_C0_u20_backward':back_ret,'oracle_gt_backward':oracle_ret['undiscounted_return']>back_ret['undiscounted_return']})
  # Deterministic actor means at the same C0 reset state.
  acts=[]; obs,_=env.reset(seed=a.seed)
  for u in (0,10,20):
   p=torch.load(a.c0_root/f'checkpoint_update_{u:04d}.pt',map_location=env.device,weights_only=False); actor=v13.make_stage_b_actor(v9).to(env.device); actor.load_state_dict(p['actor'],strict=True); actor.eval();
   with torch.no_grad(): raw=actor.deterministic(obs['policy'])[0].detach().cpu().numpy()
   # The frozen V9 runtime uses a signed .7*a0 command.  Do not apply the
   # forward-only ReLU used by a later campaign here: this audit must report
   # the physical action actually sent by env.pre_v9().
   phys=np.r_[.70*float(raw[0]),0.,float(np.clip(1.60*raw[2],-1,1)),.25*raw[3:11]]; acts.append({'checkpoint':f'u{u}','raw_action':raw.tolist(),'physical_vx':float(phys[0]),'physical_wz':float(phys[2]),'upper_residual_norm':float(np.linalg.norm(phys[3:])),'physical_action':phys.tolist()})
  write(out/'ACTOR_MEAN_ACTIONS.json',{'deterministic_mean':True,'actions':acts})
  # Oracle action envelope from the archived FRONT/LEFT/RIGHT rollouts.
  ors=[]
  for p in a.oracle_root.glob('*/metrics.csv'):
   for r in csv.DictReader(open(p)): ors.append({'vx':float(r['physical_vx']),'wz':float(r['physical_wz']),'upper_norm':0.,'raw_vx':float(r['raw_vx']),'raw_wz':float(r['raw_wz'])})
  write(out/'ORACLE_ACTION_REACHABILITY.json',{'oracle_min_max':{'physical_vx':[min(x['vx'] for x in ors),max(x['vx'] for x in ors)],'physical_wz':[min(x['wz'] for x in ors),max(x['wz'] for x in ors)],'upper_residual_norm':[0.,0.]},'v14_c0_bounds':{'physical_vx':[-.70,.70],'physical_wz':[-1.,1.],'upper_residual_abs_bound':.25},'oracle_expressible_under_v14_c0':min(x['vx'] for x in ors)>=-.70-1e-6 and max(x['vx'] for x in ors)<=.70+1e-6 and max(abs(x['wz']) for x in ors)<=1.+1e-6})
  print(json.dumps({'fixed_vx':fixed,'oracle_return':oracle_ret,'backward_return':back_ret,'actions':acts},indent=2),flush=True)
 finally:
  try: env.close()
  finally: v6.simulation_app.close()
if __name__=='__main__': main()
