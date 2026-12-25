#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,os,subprocess,time
from pathlib import Path
def atomic(path,payload):
 path=Path(path);tmp=path.with_name(path.name+f".tmp.{os.getpid()}");tmp.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n");os.replace(tmp,path)
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--path",type=Path,required=True);ap.add_argument("--driver-pid",type=int,required=True);ap.add_argument("--status-path",type=Path);a=ap.parse_args()
 while True:
  gpu=subprocess.run(["nvidia-smi","--query-compute-apps=pid,used_memory","--format=csv,noheader"],shell=False,check=False,capture_output=True,text=True).stdout.strip();stage="SHUTDOWN_CANARY"
  if a.status_path and a.status_path.is_file():
   try:stage=json.loads(a.status_path.read_text()).get("stage",stage)
   except Exception:pass
  atomic(a.path,{"stage":stage,"driver_pid":a.driver_pid,"heartbeat_pid":os.getpid(),"gpu_compute":gpu,"timestamp":time.time()});time.sleep(15)
if __name__=="__main__":main()
