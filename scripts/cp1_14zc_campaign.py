#!/usr/bin/env python3
"""CP1.14ZC low-learning-rate adapter50 branch coordinator."""
from __future__ import annotations
import argparse, hashlib, json, os, shutil, subprocess, threading, time
from pathlib import Path
from cp1_14z_campaign import CASES, CORE, PARENT, PARENT_SHA, PYTHON, REPO, FALCON, TEACHER, TEACHER_MANIFEST, PAIRED_PROTOCOL, PARENT_BASELINE
SOURCE_RUN=REPO/"runs/cp1_14za_adapter50_20260803_143726"
SOURCE_GATE=SOURCE_RUN/"evaluations/adapter_50/family_gate.json"
SOURCE_SHA="5876634bc155ae13b32fc714c954a4154fbdaa168e4ff1c2f22daa824ff404fc"
ADAPTER_LR=2.5e-5
FORBIDDEN=("model150","model200","model102","adapter75")
def sha(p):
 h=hashlib.sha256();
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()
def atomic(p,d):
 p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); t=p.with_name(p.name+f".tmp.{os.getpid()}"); t.write_text(json.dumps(d,indent=2,sort_keys=True)+"\n"); os.replace(t,p)
class Coordinator:
 def __init__(self,root,video):
  self.root=Path(root).resolve(); self.video=Path(video).resolve(); self.started=time.time(); self.stop=threading.Event(); self.training_started=False; self.stage="PREFLIGHT"; self.root.mkdir(parents=True,exist_ok=True); self.video.mkdir(parents=True,exist_ok=True); self.log_path=self.root/"campaign.log"
  for d in ("checkpoints","evaluations","worker_results","videos"): (self.root/d).mkdir(parents=True,exist_ok=True)
 def log(self,m):
  with self.log_path.open("a") as f:f.write(time.strftime("%Y-%m-%dT%H:%M:%SZ",time.gmtime())+" "+m+"\n")
 def status(self,stage,state,detail=""):
  self.stage=stage; atomic(self.root/"status.json",{"stage":stage,"status":state,"detail":detail,"training_started":self.training_started,"formal_training_started":self.training_started,"overnight_started":False,"updated_at":time.time()})
 def heartbeat(self):
  while not self.stop.is_set():
   try:g=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader"],capture_output=True,text=True,check=False,timeout=10).stdout.strip()
   except Exception as e:g="query_error:"+type(e).__name__
   atomic(self.root/"heartbeat.json",{"driver_pid":os.getpid(),"stage":self.stage,"timestamp":time.time(),"elapsed_s":time.time()-self.started,"gpu_compute":g}); self.stop.wait(30)
 def run(self,args,timeout,label):
  self.log("START "+label+": "+" ".join(map(str,args))); env=os.environ.copy(); env["PYTHONPATH"]=f"{REPO}/scripts:{REPO}/src:{FALCON}"
  with self.log_path.open("a") as f:r=subprocess.run([str(x) for x in args],cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=timeout,check=False)
  self.log("END "+label+": rc="+str(r.returncode))
  if r.returncode:raise RuntimeError(label+" failed rc="+str(r.returncode))
 def preflight(self):
  out=self.root/"adapter50_low_lr_branch_preflight.json"; d=json.loads(out.read_text()) if out.is_file() else None
  if d is None: raise RuntimeError("EXTERNAL_AUTHORITATIVE_PREFLIGHT_REQUIRED")
  if d.get("status")!="PASS" or not d.get("prelaunch_resource_pass"):raise RuntimeError("ADAPTER50_LOW_LR_PREFLIGHT_FAILED")
  if d.get("checkpoint_sha256")!=SOURCE_SHA:raise RuntimeError("ADAPTER50_SOURCE_SHA_MISMATCH")
  atomic(self.root/"adapter50_checkpoint_manifest.json",{"checkpoint_path":d["checkpoint_path"],"checkpoint_sha256":SOURCE_SHA,"source_adapter_update":50,"low_lr_branch_update":0,"role":"FAMILY_ADAPTER","preflight":str(out)}); return Path(d["checkpoint_path"]),d
 def train(self,stage,start,delta,resume,source_root,envs,reset):
  end=start+delta; self.training_started=True; self.status("TRAIN_"+stage,"RUNNING",f"branch {start}->{end}, envs={envs}")
  args=[PYTHON,REPO/"scripts/cp1_14zc_train_worker.py","--run-root",self.root,"--stage",stage,"--num-envs",envs,"--updates",delta,"--checkpoint-interval",delta,"--resume",resume,"--load-mode","ADAPTER_RESUME","--authorized-resume-root",source_root,"--branch-start",start,"--source-adapter-update",50,"--adapter-lr",ADAPTER_LR]
  if reset:args.append("--reset-adapter-moments")
  try:self.run(args,27000,"train_"+stage); actual=envs
  except RuntimeError as e:
   rp=self.root/stage/"worker_result.json"; text=str(e)+(rp.read_text() if rp.is_file() else "")
   if envs!=2048 or not any(x in text.lower() for x in ("out of memory","outofmemoryerror","cublas_status_alloc_failed")):raise
   stage+="_1024"; args[args.index("--stage")+1]=stage; args[args.index("--num-envs")+1]=1024; self.run(args,27000,"train_"+stage); actual=1024
  r=json.loads((self.root/stage/"worker_result.json").read_text())
  if not r.get("completed"):raise RuntimeError(r.get("error",stage+" incomplete"))
  ck=self.root/"checkpoints"/f"low_lr_{end:03d}.pt"; shutil.copy2(r["final_checkpoint"],ck); r.update({"actual_envs":actual,"checkpoint_copy":str(ck),"source_adapter_update":50,"low_lr_branch_update":end}); atomic(self.root/"worker_results"/f"{stage}.json",r); return ck,r
 def eval(self,update,ck,quick,seed=35,independent=False):
  name=("independent_"+str(seed) if independent else "branch_"+str(update)); root=self.root/"evaluations"/name; s=root/"student"; t=root/"teacher"; s.mkdir(parents=True,exist_ok=True); t.mkdir(parents=True,exist_ok=True)
  config=json.loads(PAIRED_PROTOCOL.read_text())["config_sha"]; cases=CORE+("stand",) if quick else CASES
  for c in cases:
   pair=f"cp1_14zc_{seed}_{c}"; common=[PYTHON,REPO/"scripts/cp1_14zc_case_eval.py","--case",c,"--num-envs",4,"--duration",10.0,"--seed",seed,"--pair-id",pair,"--config-sha",config]; self.status("EVAL_"+name,"RUNNING",c); self.run(common+["--policy","teacher","--output",t/f"{c}.json"],180,name+"_teacher_"+c); self.run(common+["--policy","student","--family-adapter","--checkpoint",ck,"--output",s/f"{c}.json"],180,name+"_student_"+c)
  gate=root/"family_gate.json"; cmd=[PYTHON,REPO/"scripts/cp1_14z_gate.py","--student-dir",s,"--teacher-dir",t,"--output",gate,"--update",update,"--checkpoint",ck,"--parent-baseline",PARENT_BASELINE];
  if quick:cmd.append("--quick")
  try:self.run(cmd,180,name+"_gate")
  except RuntimeError:
   if not gate.is_file():raise
  return gate
 def hard(self,g):return bool(g.get("valid") and g.get("finite") and g.get("non_timeout_termination_count")==0 and g.get("core_direction_pass_count")==4 and g.get("lower_action_delta_p99",99)<=.20 and g.get("upper_action_delta_max",99)<1e-6 and g.get("command_route_and_artifact_pass"))
 def worker_hard(self,r):
  a=r.get("contract_after",{}); s=r.get("observation_schema",{}); return bool(r.get("completed") and r.get("checkpoint_reload_pass") and r.get("resume_action_equivalence_pass") and r.get("critic_resume_pass") and r.get("frozen_hash_pass") and r.get("action_std_parent_equal") and a.get("model100_base_hash_unchanged") and a.get("teacher_lower_hash_unchanged") and a.get("teacher_upper_hash_unchanged") and a.get("upper_actor_hash_unchanged") and (s.get("legacy_actor_dim"),s.get("student_lower_dim"),s.get("critic_dim"))==(575,581,128))
 def decision(self,gate,baseline,worker,update,ind=None):
  g=json.loads(Path(gate).read_text()); b=json.loads(Path(baseline).read_text()); ratios={k:float(g[k+"_core_score"])/float(b[k+"_core_score"]) for k in ("translation","yaw","combined")}; out={"target_branch_update":update,"source_adapter_update":50,"low_lr_branch_update":update,"adapter_lr":ADAPTER_LR,"reset_adapter_moments":True,"worker_hard_pass":self.worker_hard(worker),"canonical_gate":g,"ratios_to_adapter50":ratios,"independent_gate":json.loads(Path(ind).read_text()) if ind else None}; return out
 def execute(self):
  self.status("PREFLIGHT","RUNNING","CPU authoritative preflight"); base,pre=self.preflight(); atomic(self.root/"provenance.json",{"stage":"CP1.14ZC_ADAPTER50_LOW_LR_BEST_CHECKPOINT_RECOVERY_AND_PROGRESSIVE_SCALE","source_run":str(SOURCE_RUN),"source_checkpoint":str(base),"source_checkpoint_sha256":SOURCE_SHA,"source_adapter_update":50,"low_lr_branch_update":0,"adapter_lr":ADAPTER_LR,"reset_adapter_moments":True,"parent_model100_sha256":PARENT_SHA,"official_onnx_sha256":"8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0","policy_architecture_changed":False,"reward_changed":False,"forbidden_routes":list(FORBIDDEN)})
  if (self.root/"smoke_status.json").is_file():
   sr=json.loads((self.root/"smoke_status.json").read_text())["worker"]
  else:
   sm,sr=self.train("smoke",0,2,base,SOURCE_RUN,64,True); atomic(self.root/"smoke_status.json",{"status":"PASS","worker":sr,"checkpoint":str(sm)})
  if (self.root/"capacity_status.json").is_file():
   cr=json.loads((self.root/"capacity_status.json").read_text())["worker"]
  else:
   cap,cr=self.train("capacity",0,2,base,SOURCE_RUN,2048,True); atomic(self.root/"capacity_status.json",{"status":"PASS","worker":cr,"checkpoint":str(cap)})
  current=base; baseline=SOURCE_GATE; records=[]
  for target,delta in ((5,5),(10,5),(20,10),(35,15),(50,15)):
   ck=self.root/"checkpoints"/f"low_lr_{target:03d}.pt"; wrp=self.root/"worker_results"/f"branch_{target:03d}.json"
   if ck.is_file() and wrp.is_file():wr=json.loads(wrp.read_text())
   else:ck,wr=self.train(f"branch_{target:03d}",target-delta,delta,current,self.root if target>5 else SOURCE_RUN,2048,target==5)
   gp=self.eval(target,ck,target<50); ind=self.eval(target,ck,True,145,True) if target in (5,10,50) else None; d=self.decision(gp,baseline,wr,target,ind); records.append(d); r=d["ratios_to_adapter50"]; hard=self.hard(d["canonical_gate"]) and d["worker_hard_pass"]; trend=(r["translation"]<=1.03 and r["yaw"]<=1.03 and r["combined"]<=1.02) if target<=10 else (r["translation"]<=1.05 and r["yaw"]<=1.05 and r["combined"]<=1.05)
   if not(hard and trend): atomic(self.root/"final_summary.json",{"status":"BLOCKED","classification":f"LOW_LR_BRANCH_GATE_FAILED_{target:03d}","best_checkpoint":str(base),"best_checkpoint_sha256":sha(base),"source_adapter_update":50,"low_lr_branch_update":target,"gates":records,"auto_scale_to_1000":False}); self.status("STOPPED","BLOCKED",f"branch {target} gate failed"); self.stop.set(); return
   current=ck
   if r["combined"]<.99 and r["translation"]<=1.02 and r["yaw"]<=1.02: shutil.copy2(ck,self.root/"checkpoints"/"best_low_lr.pt")
  atomic(self.root/"final_summary.json",{"status":"COMPLETED","classification":"LOW_LR_BRANCH_050_ROBUST_PASS","best_checkpoint":str(current),"best_checkpoint_sha256":sha(current),"source_adapter_update":50,"low_lr_branch_update":50,"gates":records,"auto_scale_to_1000":False,"next_authorized":"DRIVER_GATED_EXTENSION_TO_300"}); self.status("COMPLETED","COMPLETED","branch050 robust"); self.stop.set()
def main():
 ap=argparse.ArgumentParser(); ap.add_argument("--run-root",type=Path,required=True); ap.add_argument("--video-root",type=Path,required=True); a=ap.parse_args(); c=Coordinator(a.run_root,a.video_root); threading.Thread(target=c.heartbeat,daemon=True).start()
 try:c.execute()
 except Exception as e:atomic(c.root/"final_summary.json",{"status":"BLOCKED","error":type(e).__name__+": "+str(e),"auto_scale_to_1000":False}); c.status("FAILED","BLOCKED",str(e)); c.stop.set(); raise
 return 0
if __name__=="__main__":raise SystemExit(main())
