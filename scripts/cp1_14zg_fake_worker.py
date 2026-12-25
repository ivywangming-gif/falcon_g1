#!/usr/bin/env python3
from __future__ import annotations
import argparse,os,signal,subprocess,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json,install_parent_death_contract,durable_trace,fsync_file,sha256,signal_compute_commit
def main():
 ap=argparse.ArgumentParser();ap.add_argument("--mode",choices=("normal","post_commit_hang","precommit_hang","ignore_sigterm","child_hang","high_volume_stdout"),required=True);ap.add_argument("--commit-fd",type=int,required=True);ap.add_argument("--stage-dir",type=Path,required=True);ap.add_argument("--expected-parent-pid",type=int,required=True);a=ap.parse_args();install_parent_death_contract(a.expected_parent_pid,a.stage_dir);stage=a.stage_dir.resolve();stage.mkdir(parents=True,exist_ok=True)
 if a.mode=="high_volume_stdout":
  for _ in range(32768):print("X"*128)
 if a.mode=="precommit_hang":signal.signal(signal.SIGTERM,signal.SIG_DFL);signal.pause();return
 artifact=stage/"fake_artifact.json";durable_atomic_json(artifact,{"status":"PASS","mode":a.mode});fsync_file(artifact);compute={"compute_status":"PASS","compute_complete":True,"cleanup_complete":False,"stage":"fake","worker_pid":os.getpid(),"worker_pgid":os.getpgrp(),"checkpoint":None,"checkpoint_sha256":None,"checkpoint_validated":True,"learn_call_count":0,"updates_completed":0,"frozen_hash_pass":True,"finite":True,"artifact":str(artifact),"artifact_sha256":sha256(artifact)};durable_atomic_json(stage/"compute_result.json",compute);fsync_file(stage/"compute_result.json");durable_atomic_json(stage/"stage_compute_committed.json",{"status":"PASS","fsync_complete":True});fsync_file(stage/"stage_compute_committed.json");durable_trace(stage/"shutdown_trace.jsonl","COMPUTE_COMMITTED");signal_compute_commit(a.commit_fd)
 if a.mode in ("normal","high_volume_stdout"):durable_trace(stage/"shutdown_trace.jsonl","PROCESS_EXIT_REQUESTED");return
 if a.mode in ("ignore_sigterm","child_hang"):signal.signal(signal.SIGTERM,signal.SIG_IGN)
 if a.mode=="child_hang":subprocess.Popen([__import__('sys').executable,"-c","import signal;signal.signal(signal.SIGTERM,signal.SIG_IGN);signal.pause()"])
 signal.pause()
if __name__=="__main__":main()
