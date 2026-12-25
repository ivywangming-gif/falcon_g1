#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,os,time
from pathlib import Path
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push").resolve();OLD={(REPO/"runs/cp1_14ze_lifecycle_20260804_014147").resolve(),(REPO/"runs/cp1_14zf_lifecycle_20260804_020123").resolve(),(REPO/"runs/cp1_14zg_lifecycle_20260804_023835").resolve()}
def atomic(path,payload):
 path=Path(path);tmp=path.with_name(path.name+f".tmp.{os.getpid()}");tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(tmp,path)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("mode",choices=("init","ready"));ap.add_argument("--run-root",required=True);ap.add_argument("--startup-channel",required=True);ap.add_argument("--driver-pid",type=int,required=True);ap.add_argument("--parent-pid",type=int,required=True);ap.add_argument("--driver",required=True);ap.add_argument("--cwd",required=True);a=ap.parse_args();root=Path(a.run_root).resolve()
 if not root.is_absolute() or root in OLD or not a.startup_channel:raise ValueError("ZF_DRIVER_ARGUMENT_CONTRACT_FAILED")
 if a.mode=="init":
  atomic(root/"startup_argv.json",{"argc":2,"argv0":a.driver,"argv1":a.run_root,"received_argv":[a.run_root,a.startup_channel],"resolved_run_root":str(root),"startup_channel":a.startup_channel,"driver_pid":a.driver_pid,"parent_pid":a.parent_pid,"cwd":a.cwd,"timestamp":time.time()})
  atomic(root/"status.json",{"stage":"SHUTDOWN_CANARY","status":"DRIVER_BOOTSTRAP","detail":"startup barrier preparation","video_started":False,"critic_training_started":False,"adapter_training_started":False,"formal_training_started":False,"training_started":False,"updated_at":time.time()})
  atomic(root/"heartbeat.json",{"stage":"SHUTDOWN_CANARY","driver_pid":a.driver_pid,"gpu_compute":"","startup_barrier_pending":True,"timestamp":time.time()});return 0
 for name in ("static_tests.json","pipeline_self_review.json","pipeline_preflight.json","launcher_self_review.json","argv_probe.json","scientific_baseline.json"):
  path=root/name
  if not path.is_file():raise FileNotFoundError(str(path))
  data=json.loads(path.read_text())
  if data.get("status")!="PASS":raise RuntimeError(f"bootstrap artifact failed: {name}")
 from falcon_g1.cp1_14ze_pipeline import STAGE_PLAN,CANARY_STAGE_PLAN
 if STAGE_PLAN["adapter_025"]!={"start":10,"target":25,"updates":15} or CANARY_STAGE_PLAN["critic_warmup"]["updates"]!=1:raise RuntimeError("stage plan validation failed")
 atomic(root/"startup_ready.json",{"status":"PASS","argv_contract_pass":True,"run_root":str(root),"driver_pid":a.driver_pid,"stage":"SHUTDOWN_CANARY","stage_plan_validated":True,"preflight_validated":True,"self_review_validated":True,"timestamp":time.time()});return 0
if __name__=="__main__":raise SystemExit(main())
