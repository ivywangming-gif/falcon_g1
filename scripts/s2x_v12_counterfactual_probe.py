#!/usr/bin/env python3
import argparse, importlib.util, json, types, time
from pathlib import Path
import torch

def load():
 p=Path(__file__).with_name('s2x_vofa_g1_v12_acquisition_rebuild.py'); sp=importlib.util.spec_from_file_location('v12base_cf',p); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m

def main():
 p=argparse.ArgumentParser(); p.add_argument('--run-root',type=Path,required=True); a=p.parse_args(); a.run_root.mkdir(parents=True,exist_ok=True)
 v12=load(); v11=v12.load_v11(); args=types.SimpleNamespace(num_envs=1,seed=42,candidate='v11a'); t=time.time(); v10=v11.load_v10(); v9,v6,env=v11.build_env(args,'train',a.run_root,v10); (a.run_root/'SETUP.json').write_text(json.dumps({'setup_s':time.time()-t}));
 try:
  v9._set_fixed_eval_task(env,(1.8,0.0),(3.0,0.0)); (a.run_root/'TASK.json').write_text('{}')
  obs=env._get_observations(); rows=[]
  for avx in (-.10,0,.01,.10,.43):
   env.reset(seed=42); v9._set_fixed_eval_task(env,(1.8,0.0),(3.0,0.0)); r0=env.robot.data.root_pos_w[0,:2].clone(); centers=env._sphere_centers(); boxp=env.box.data.root_pos_w; d0=float(torch.linalg.vector_norm(centers-boxp[:,None,:],dim=-1)[0].mean()); dpre0=float(v11.v11_potentials(env)[2][0]); term_hist={}; rew_hist=[]
   for k in range(50):
    act=torch.zeros((1,11),device=env.device); act[:,0]=avx; obs,rew,term,trunc,info=env.step(act); rew_hist.append(float(rew[0])); [term_hist.setdefault(kk,[]).append(float(vv[0])) for kk,vv in env.latest_terms.items() if hasattr(vv,'ndim') and vv.ndim==1]
   d1=float((env.latest_metrics['left_distance'][0]+env.latest_metrics['right_distance'][0])/2); r1=env.robot.data.root_pos_w[0,:2]; dpre1=float(v11.v11_potentials(env)[2][0]);
   rows.append({'raw_a_vx':avx,'physical_vx':float(env.command[0,0]),'root_displacement_m':float(torch.linalg.vector_norm(r1-r0)),'reach_change':d0-d1,'d_pre_change':dpre0-dpre1,'action_rate_penalty_final':float(env.latest_terms.get('command_smoothness_penalty',torch.zeros(1))[0]),'action_rate_penalty_mean':float(sum(term_hist.get('command_smoothness_penalty',[0]))/len(term_hist.get('command_smoothness_penalty',[1]))),'action_rate_penalty_min':float(min(term_hist.get('command_smoothness_penalty',[0]))),'reward_mean':float(sum(rew_hist)/len(rew_hist)),'reward_terms_mean':{kk:float(sum(vv)/len(vv)) for kk,vv in term_hist.items()},'duration_s':1.0})
   (a.run_root/f'CASE_{avx:+.2f}.json').write_text(json.dumps(rows[-1],indent=2))
  (a.run_root/'COUNTERFACTUAL.json').write_text(json.dumps({'cases':rows,'mapping':'V11 forward-only'},indent=2)); print(json.dumps(rows),flush=True)
 finally:
  pass
if __name__=='__main__': main()
