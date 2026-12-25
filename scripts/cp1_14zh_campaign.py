#!/usr/bin/env python3
"""CP1.14ZH shutdown and lifecycle canaries; deliberately no formal training."""
from __future__ import annotations
import argparse,json,os,subprocess,sys,time,traceback
from pathlib import Path
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push");PYTHON=Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python");FALCON=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
sys.path[:0]=[str(REPO/"scripts"),str(REPO/"src"),str(FALCON)]
import cp1_13r_bootstrap as _compat
from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json,sha256
from cp1_14zh_stage_guard import run_stage_guard
class Campaign:
 def __init__(self,root,channel):
  self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True);self.channel=channel;self.signaled=False;self.flags={"critic_training_started":False,"adapter_training_started":False,"formal_training_started":False}
 def env(self):
  value=os.environ.copy();value["PYTHONPATH"]=f"{REPO}/scripts:{REPO}/src:{FALCON}";return value
 def status(self,stage,state,detail="",**extra):
  durable_atomic_json(self.root/"status.json",{"stage":stage,"status":state,"detail":detail,"video_started":False,"training_started":self.flags["critic_training_started"] or self.flags["adapter_training_started"],**self.flags,"updated_at":time.time(),**extra})
 def callback(self,stage,kind):
  def update(event,pid,compute,cleanup):
   if event=="PROCESS_STARTED":
    if kind=="critic":self.flags["critic_training_started"]=True
    if kind=="adapter":self.flags["adapter_training_started"]=True
   self.status(stage,"RUNNING" if event!="CLEANUP_COMMITTED" else "STAGE_COMPLETE",event,worker_pid=pid,compute_complete=compute,process_exit_complete=cleanup,cleanup_complete=cleanup)
   if event=="PROCESS_STARTED" and not self.signaled:
    subprocess.run(["tmux","wait-for","-S",self.channel],shell=False,check=True);self.signaled=True
  return update
 def guard(self,args,stage_dir,timeout,stage,kind):
  return run_stage_guard(args,stage_dir,timeout,self.env(),self.callback(stage,kind),self.root/"active_stage_guard.json")
 def shutdown(self):
  stage=self.root/"shutdown_canary";args=[PYTHON,REPO/"scripts/cp1_14zg_shutdown_worker.py","--num-envs","8"]
  result,compute,cleanup=self.guard(args,stage,900,"SHUTDOWN_CANARY","shutdown")
  passed=all((compute["compute_complete"],cleanup["cleanup_valid"],cleanup["process_group_empty"],cleanup["gpu_process_empty"],result["next_stage_authorized"]))
  summary={"status":"PASS" if passed else "FAIL","stage_result_path":str(stage/"stage_result.json"),"compute_result_path":str(stage/"compute_result.json"),"cleanup_result_path":str(stage/"cleanup_result.json"),"cleanup_mode":cleanup["cleanup_mode"],"worker_pid":compute["worker_pid"],"worker_pgid":compute["worker_pgid"],"formal_training_started":False}
  durable_atomic_json(self.root/"shutdown_canary_result.json",summary)
  if not passed:raise RuntimeError("ZH_SHUTDOWN_CANARY_FAILED")
 def train(self,root,stage,mode,resume=None,manifest=None):
  args=[PYTHON,REPO/"scripts/cp1_14zg_train_worker.py","--run-root",root,"--stage",stage,"--num-envs","8","--mode",mode,"--canary"]
  if resume:args+=["--resume",resume,"--resume-manifest",manifest]
  kind="critic" if mode=="warmup" else "adapter";label="LIFECYCLE_CANARY_"+stage.upper()
  result,compute,cleanup=self.guard(args,root/stage,27000,label,kind)
  manifest_path=root/stage/"checkpoint_manifest.json";cm=json.loads(manifest_path.read_text()) if manifest_path.is_file() else None
  return Path(compute["checkpoint"]),compute,cm,result,cleanup
 def validate_warmup(self,stage_dir,checkpoint):
  output=stage_dir/"checkpoint_manifest.json";compute=stage_dir/"compute_result.json"
  proc=subprocess.run([PYTHON,REPO/"scripts/cp1_14zi_checkpoint_validator.py","--checkpoint",checkpoint,"--compute-result",compute,"--output",output],shell=False,check=False,env=self.env(),capture_output=True,text=True,timeout=180)
  if proc.returncode!=0:
   durable_atomic_json(stage_dir/"checkpoint_validation_failure.json",{"status":"FAIL","return_code":proc.returncode,"stdout":proc.stdout,"stderr":proc.stderr})
   raise RuntimeError("CHECKPOINT_MANIFEST_VALIDATION_FAILED")
  data=json.loads(output.read_text())
  if data.get("status")!="PASS":raise RuntimeError("CHECKPOINT_MANIFEST_VALIDATION_FAILED")
  return data
 def validate_adapter(self,stage_dir,checkpoint):
  output=stage_dir/"checkpoint_manifest.json";compute=stage_dir/"compute_result.json"
  proc=subprocess.run([PYTHON,REPO/"scripts/cp1_14zi_adapter_validator.py","--checkpoint",checkpoint,"--compute-result",compute,"--output",output],shell=False,check=False,env=self.env(),capture_output=True,text=True,timeout=180)
  if proc.returncode!=0:
   durable_atomic_json(stage_dir/"checkpoint_validation_failure.json",{"status":"FAIL","return_code":proc.returncode,"stdout":proc.stdout,"stderr":proc.stderr})
   raise RuntimeError("CHECKPOINT_MANIFEST_VALIDATION_FAILED")
  data=json.loads(output.read_text())
  if data.get("status")!="PASS":raise RuntimeError("CHECKPOINT_MANIFEST_VALIDATION_FAILED")
  return data
 def evaluate(self,root,checkpoint):
  stage=root/"evaluation/stand";output=stage/"result.json"
  args=[PYTHON,REPO/"scripts/cp1_14zg_case_eval.py","--policy","student","--case","stand","--output",output,"--num-envs","1","--duration","1.0","--seed","35","--pair-id","zh_stand","--checkpoint",checkpoint,"--family-adapter"]
  result,compute,cleanup=self.guard(args,stage,180,"LIFECYCLE_CANARY_EVALUATION","evaluation")
  return json.loads(output.read_text()),compute,result,cleanup
 def lifecycle(self):
  root=self.root/"lifecycle_canary";warm,wc,wm,ws,wcl=self.train(root,"critic_warmup","warmup")
  wm=self.validate_warmup(root/"critic_warmup",warm)
  adapter,ac,am,ass,acl=self.train(root,"adapter_001","adapter",warm,root/"critic_warmup/checkpoint_manifest.json")
  am=self.validate_adapter(root/"adapter_001",adapter)
  ev,ec,es,ecl=self.evaluate(root,adapter)
  pids=[wc["worker_pid"],ac["worker_pid"],ec["worker_pid"]];pgids=[wc["worker_pgid"],ac["worker_pgid"],ec["worker_pgid"]]
  passed=(len(set(pids))==3 and len(set(pgids))==3 and wc["learn_call_count"]==ac["learn_call_count"]==1 and ec["learn_call_count"]==0 and wm["actor_unchanged"] and not any(wm["adapter_changed"].values()) and wm["critic_changed"] and am["canary_stand_only_adapter_change"] and am["adapter_changed"]=={"stand":True,"translation":False,"yaw":False} and am["critic_changed"] and all(wm["frozen_hashes_unchanged"].values()) and all(am["frozen_hashes_unchanged"].values()) and wm["base_unchanged"] and am["base_unchanged"] and am["checkpoint_roundtrip_max_abs_error"]<=1e-6 and ev["result_complete"] and ev["status"]=="PASS" and all(x["cleanup_valid"] and x["orphan_count"]==0 for x in (wcl,acl,ecl)) and all(x["next_stage_authorized"] for x in (ws,ass,es)))
  durable_atomic_json(self.root/"lifecycle_canary_manifest.json",{"status":"PASS" if passed else "FAIL","process_pids":pids,"process_pgids":pgids,"process_pid_isolation":len(set(pids))==3 and len(set(pgids))==3,"warmup":{"compute":wc,"checkpoint":wm,"stage":ws,"cleanup":wcl},"adapter":{"compute":ac,"checkpoint":am,"stage":ass,"cleanup":acl},"evaluation":{"result":ev,"compute":ec,"stage":es,"cleanup":ecl},"no_shared_runtime":True,"one_learn_call_per_training_worker":True,"no_orphan":all(x["orphan_count"]==0 for x in (wcl,acl,ecl)),"formal_training_started":False})
  if not passed:raise RuntimeError("ZH_LIFECYCLE_CANARY_FAILED")
  self.status("LIFECYCLE_CANARY_COMPLETE","COMPLETED","stop before formal",formal_training_started=False)
 def execute(self,shutdown_only=False,lifecycle_only=False,warmup_validator_only=False):
  self.status("SHUTDOWN_CANARY","STARTING","single-owner stage guard",formal_training_started=False)
  if warmup_validator_only:
   self.status("CRITIC_WARMUP_1","STARTING","warmup plus independent checkpoint validator")
   root=self.root/"critic_warmup_canary";checkpoint,compute,manifest,stage,cleanup=self.train(root,"critic_warmup","warmup")
   self.validate_warmup(root/"critic_warmup",checkpoint)
   self.status("CRITIC_WARMUP_1","COMPLETED","checkpoint validator PASS",formal_training_started=False)
   return
  if not lifecycle_only:self.shutdown()
  if not shutdown_only:self.lifecycle()
 def run(self,shutdown_only=False,lifecycle_only=False,warmup_validator_only=False):
  try:self.execute(shutdown_only=shutdown_only,lifecycle_only=lifecycle_only,warmup_validator_only=warmup_validator_only)
  except BaseException as exc:
   durable_atomic_json(self.root/"failure.json",{"status":"BLOCKED","error":f"{type(exc).__name__}: {exc}","traceback":traceback.format_exc(),"formal_training_started":False})
   self.status("FAILED","BLOCKED",str(exc),formal_training_started=False)
   if not self.signaled:subprocess.run(["tmux","wait-for","-S",self.channel],shell=False,check=False);self.signaled=True
   raise
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--run-root",type=Path,required=True);ap.add_argument("--startup-channel",required=True);ap.add_argument("--shutdown-only",action="store_true");ap.add_argument("--lifecycle-only",action="store_true");ap.add_argument("--warmup-validator-only",action="store_true");a=ap.parse_args();Campaign(a.run_root,a.startup_channel).run(shutdown_only=a.shutdown_only,lifecycle_only=a.lifecycle_only,warmup_validator_only=a.warmup_validator_only)
if __name__=="__main__":main()
