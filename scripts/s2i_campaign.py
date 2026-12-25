#!/usr/bin/env python3
"""S2I staged lower-only no-box campaign supervisor."""
from __future__ import annotations
import argparse, json, subprocess, sys, time
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]
PYTHON=Path('/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python')
WORKER=REPO/'scripts/s2i_train_worker.py'
QREF=Path('/root/autodl-tmp/robotics/runs/s2i_no_box_push_posture_lower_adaptation_20260822_000000/S2I_QREF.json')

def write(p,v):
 p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def run_child(root,label,mode,n,its,alpha,resume=None,timeout=3600):
 log=root/'commands'/f'{label}.log'; log.parent.mkdir(parents=True,exist_ok=True)
 argv=[str(PYTHON),str(WORKER),'--run-root',str(root),'--label',label,'--mode',mode,'--num-envs',str(n),'--iterations',str(its),'--alpha-max',str(alpha),'--qref-json',str(QREF),'--seed','42','--save-iterations','20,40,60,80,100']
 if resume: argv += ['--resume',str(resume)]
 rec={'argv':argv,'started_unix_s':time.time(),'log':str(log)}; write(root/'commands'/f'{label}.json',rec)
 with log.open('w') as f: rc=subprocess.run(argv,cwd=REPO,stdout=f,stderr=subprocess.STDOUT,timeout=timeout).returncode
 rec.update({'returncode':rc,'finished_unix_s':time.time()}); write(root/'commands'/f'{label}.json',rec)
 if rc!=0: raise RuntimeError(f'CHILD_FAILED:{label}:{rc}')
 result=json.loads((root/'training'/label/'worker_result.json').read_text())
 if result.get('status')!='PASS': raise RuntimeError(f'WORKER_FAIL:{label}')
 return result

def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--run-root',type=Path,required=True); ap.add_argument('--resume',type=Path,required=True); ap.add_argument('--start-alpha',type=float,default=.2); ap.add_argument('--num-envs',type=int,default=512); args=ap.parse_args()
 root=args.run_root.resolve(); root.mkdir(parents=True,exist_ok=True); write(root/'S2I_CAMPAIGN_SPEC.json',{'campaign':'S2I_NOBOX_PUSH_POSTURE_LOWER_ADAPTATION','qref':str(QREF),'alphas':[.2,.4,.6,.8,1.0],'envs':args.num_envs,'updates_per_canary':20,'command':[.3,0,0],'walking_flag':1,'upper_trainable':False,'box':False,'contact':False,'force':False})
 current=args.resume.resolve(); current_iter=2; rows=[]
 for alpha,target in zip((.2,.4,.6,.8,1.0),(20,40,60,80,100)):
  if alpha < args.start_alpha-1e-8: continue
  its=max(0,target-current_iter)
  if its:
   label=f'alpha{int(round(alpha*100)):03d}_to{target:03d}'
   result=run_child(root,label,'train',args.num_envs,its,alpha,current)
   current=Path(result['final_checkpoint']['checkpoint']); current_iter=target
  else: label=f'alpha{int(round(alpha*100)):03d}_at{target:03d}'
  canary_label=f'canary_alpha{int(round(alpha*100)):03d}_u{target:03d}'
  canary=run_child(root,canary_label,'canary',1,1,alpha,current,timeout=600)
  c=canary['canary']; row={'alpha':alpha,'target_update':target,'checkpoint':str(current),'canary':c}; rows.append(row); write(root/'s2i_progress.json',{'rows':rows,'current_alpha_max':alpha,'current_checkpoint':str(current)})
  if c.get('fall') or c.get('root_vx_last2s_mps',0.0)>0.6 or not c.get('continuous_gate',False):
   write(root/'campaign_status.json',{'status':'STOPPED_CANARY_FAIL','alpha_max':alpha,'rows':rows,'best_checkpoint':str(current)}); return
 write(root/'campaign_status.json',{'status':'COMPLETE_ALPHA1','alpha_max':1.0,'rows':rows,'best_checkpoint':str(current)})
if __name__=='__main__': main()
