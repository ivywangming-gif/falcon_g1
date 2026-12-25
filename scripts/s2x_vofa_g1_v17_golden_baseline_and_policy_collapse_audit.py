#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, importlib.util, json, math, sys, types
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
V16=HERE/'s2x_vofa_g1_v16b_contact_causal_and_ppo.py'
def load(p,n):
    sp=importlib.util.spec_from_file_location(n,p); m=importlib.util.module_from_spec(sp); sys.modules[n]=m; sp.loader.exec_module(m); return m
def clean(x):
    if hasattr(x,'detach'): return clean(x.detach().cpu().tolist())
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x,(np.integer,int,bool)) or x is None or isinstance(x,str): return x
    return str(x)
def write(p,x): p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(clean(x),indent=2,sort_keys=True)+'\n')
def link_name(env,v6):
    try:
        mat=env._box_contact_matrix()[0].detach().cpu().numpy(); ids=env.illegal_ids.detach().cpu().numpy(); vals=np.linalg.norm(mat[ids],axis=1); j=int(np.argmax(vals)); names=getattr(v6,'BOX_CONTACT_NAMES',()); return names[int(ids[j])] if names else f'id_{int(ids[j])}'
    except Exception: return 'UNAVAILABLE'
def build(runroot, gap=.25, friction=.15):
    v16=load(V16,'v17_v16'); ns=types.SimpleNamespace(num_envs=1,seed=42,candidate='v11a'); paper,v9,v13,v6,env=v16.load(V16,'v17_inner').build_env(ns,runroot,'eval') if False else (None,None,None,None,None)
    # use V16's own V16P base builder; no high-level checkpoint is loaded
    base=load(v16.V16P,'v17_base'); ns=types.SimpleNamespace(num_envs=1,seed=42,candidate='v11a'); paper,v9,v13,v6,env=base.build_env(ns,runroot,'eval'); v16.install_fixed(env,gap,friction); return v16,paper,v9,v13,v6,env
def run_fixed(runroot, label, raw_vx=.30, upper=None, actor=None, seconds=30.):
    import torch
    v16,paper,v9,v13,v6,env=build(runroot,.25,.15)
    obs,_=env.reset(seed=42); gd0=float(torch.linalg.vector_norm(env.v9_goal[0]-env.box.data.root_pos_w[0]).item()); rows=[]; fl=fr=fb=None; first_illegal=None; illegal_link=None; cur=longest=0.; success=None; success_run=0.; term=None; contact_seen=False
    steps=int(round(min(seconds,30.)/.02))
    for k in range(steps):
        with torch.no_grad():
            if actor is None:
                a=torch.zeros((1,11),device=env.device); a[0,0]=raw_vx/.70
            else:
                raw=actor.deterministic(obs['policy']); a=v16.full_action(raw,env.device)
                if upper=='fixed': a[:,3:11]=0.;
                if raw_vx is not None: a[:,0]=raw_vx/.70
            nxt,reward,te,tr,_=env.step(a)
        t=(k+1)*.02; met=env.latest_metrics; l=bool(met['left_contact'][0]); r=bool(met['right_contact'][0]); bil=l and r; ill=float(met['illegal_force'][0])>v6.ILLEGAL_TERMINATION_FORCE_N; gd=float(met['goal_distance'][0]); contact_seen |= l or r
        if l and fl is None: fl=t
        if r and fr is None: fr=t
        if bil and fb is None: fb=t
        if bil: cur+=.02; longest=max(longest,cur)
        else: cur=0.
        if ill and first_illegal is None: first_illegal=t; illegal_link=link_name(env,v6)
        if gd<=.30: success_run+=.02
        else: success_run=0.
        if success_run>=2.0 and success is None: success=t
        if bool((te|tr)[0]) and term is None: term=t
        rows.append({'time_s':t,'goal_distance':gd,'root_vx':float(met['root_vx'][0]),'box_vx':float(met['box_vx'][0]),'left_contact':l,'right_contact':r,'bilateral':bil,'illegal':ill,'illegal_link':illegal_link or '','left_force':float(met['left_force'][0]),'right_force':float(met['right_force'][0]),'ee_distance':float((met['left_distance'][0]+met['right_distance'][0])*.5),'box_x':float(env.box.data.root_pos_w[0,0]),'reward':float(reward[0])})
        obs=nxt
        if success is not None or bool((te|tr)[0]): break
    out=runroot/'baseline'; out.mkdir(parents=True,exist_ok=True)
    with (out/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    last=rows[-1]; result={'case':label,'gap_m':.25,'friction':.15,'deterministic':True,'duration_s':last['time_s'],'initial_goal_distance_m':gd0,'final_goal_distance_m':last['goal_distance'],'box_goal_progress_m':gd0-last['goal_distance'],'box_displacement_m':last['box_x']-rows[0]['box_x'],'first_left_contact_s':fl,'first_right_contact_s':fr,'first_bilateral_s':fb,'bilateral_duration_s':longest,'first_illegal_s':first_illegal,'first_illegal_link':illegal_link,'goal_success':success is not None,'success_time_s':success,'termination_s':term,'root_vx_mean':float(np.mean([x['root_vx'] for x in rows])),'box_vx_mean':float(np.mean([x['box_vx'] for x in rows])),'bilateral':bool(fb is not None),'metrics':str(out/'metrics.csv')}
    write(out/'summary.json',result); env.close(); v6.simulation_app.close(); print(json.dumps(result,indent=2),flush=True); return result
if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,required=True); ap.add_argument('--mode',choices=['baseline'],default='baseline'); ap.add_argument('--seconds',type=float,default=30.); a=ap.parse_args(); run_fixed(a.run_root,'GOLDEN_FIXED_VX_FIXED_UPPER',.30,None,None,a.seconds)
