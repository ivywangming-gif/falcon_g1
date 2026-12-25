#!/usr/bin/env python3
from __future__ import annotations
import argparse,json,os,signal,time
from pathlib import Path
from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json,process_group_members
def exists(pid):
 try:os.kill(pid,0);return True
 except (ProcessLookupError,PermissionError):return False
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--run-root",type=Path,required=True);a=ap.parse_args();root=a.run_root.resolve();active=root/"active_stage_guard.json";signals=[];data=json.loads(active.read_text()) if active.is_file() else {};guard=data.get("stage_guard_pid");pgid=data.get("worker_pgid")
 if isinstance(guard,int) and exists(guard):
  try:os.kill(guard,signal.SIGTERM);signals.append(["guard","SIGTERM",guard])
  except ProcessLookupError:pass
 if isinstance(pgid,int) and process_group_members(pgid):
  try:os.killpg(pgid,signal.SIGTERM);signals.append(["worker_pgid","SIGTERM",pgid])
  except ProcessLookupError:pass
 deadline=time.monotonic()+10
 while time.monotonic()<deadline and ((isinstance(guard,int) and exists(guard)) or (isinstance(pgid,int) and process_group_members(pgid))):time.sleep(.1)
 if isinstance(pgid,int) and process_group_members(pgid):
  try:os.killpg(pgid,signal.SIGKILL);signals.append(["worker_pgid","SIGKILL",pgid])
  except ProcessLookupError:pass
 deadline=time.monotonic()+10
 while time.monotonic()<deadline and isinstance(pgid,int) and process_group_members(pgid):time.sleep(.1)
 out={"stage_guard_pid":guard,"worker_pgid":pgid,"signals_sent":signals,"stage_guard_exists":isinstance(guard,int) and exists(guard),"process_group_members":process_group_members(pgid) if isinstance(pgid,int) else [],"cleanup_pass":not (isinstance(guard,int) and exists(guard)) and not (isinstance(pgid,int) and process_group_members(pgid)),"timestamp":time.time()}
 durable_atomic_json(root/"driver_rescue_cleanup.json",out);return 0 if out["cleanup_pass"] else 1
if __name__=="__main__":raise SystemExit(main())
