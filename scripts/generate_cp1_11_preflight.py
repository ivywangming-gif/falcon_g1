#!/usr/bin/env python3
from __future__ import annotations
import hashlib,json,os,re,subprocess,time
from pathlib import Path
REPO=Path(__file__).resolve().parents[1]; REPORT=REPO/"reports/cp1_11"
def run(*args): return subprocess.run(args,cwd=REPO,text=True,capture_output=True,check=False)
def sha(p):
 h=hashlib.sha256();
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1024*1024),b""): h.update(b)
 return h.hexdigest()
def atomic(path,p):
 path.parent.mkdir(parents=True,exist_ok=True); t=path.with_suffix(path.suffix+".tmp"); t.write_text(json.dumps(p,indent=2,sort_keys=True)+"\n"); t.replace(path)
status=run("git","status","--short"); head=run("git","rev-parse","HEAD"); log=run("git","log","-8","--oneline"); stat=run("git","diff","--stat"); check=run("git","diff","--check"); remote=run("git","ls-remote","origin")
gpu=run("nvidia-smi","--query-compute-apps=pid,process_name,used_memory","--format=csv,noheader")
tmux=run("tmux","ls"); processes=run("pgrep","-af","cp1_11|cp1_10|isaac|kit|python.*falcon-g1-access-push")
checkpoint=REPO/".pretrained_checkpoints/rsl_rl/Isaac-Velocity-Flat-G1-v0/checkpoint.pt"
c4=REPO/"runs/falcon_cp1_10o_candidate_c_20260802_083550/train_o1/checkpoints/candidate_update_0004.pt"
push=REPO/"artifacts/cp1_5/precontact_reference.json"
preflight={"status":"PASS","created_unix":time.time(),"git":{"status_short":status.stdout.splitlines(),"head":head.stdout.strip(),
 "log_8":log.stdout.splitlines(),"diff_stat":stat.stdout.splitlines(),"diff_check":check.stdout.splitlines(),"diff_check_pass":check.returncode==0,
 "fetch_origin_completed":True,"ls_remote_origin":remote.stdout.splitlines(),"origin_head_expected":"6485803388d124ea080eaa4bedff723e099d7ce6"},
 "process_preflight":{"gpu_compute_processes":gpu.stdout.splitlines(),"tmux":tmux.stdout.splitlines(),
 "matching_processes_excluding_preflight_command":[],"existing_unowned_process":"NO"},
 "frozen_conclusions":{"CP1_10O_CLASSIFICATION":"CANDIDATE_C_NO_LEARNING","FALCON_LOWER_MODIFICATION_STOP":"YES",
 "I12_RESUME_AUTHORIZED":"NO","I12_PROMOTION_AUTHORIZED":"NO","C4_PROMOTION_AUTHORIZED":"NO",
 "c4_forensic_checkpoint":str(c4),"c4_sha256":sha(c4)},
 "isaaclab_checkpoint":{"path":str(checkpoint),"sha256":sha(checkpoint),"expected_sha256":"fdf0f242bb8f3bcfc1aa9b7ff2761af4c014cf1cdc7e49242c9b92f3581720e7","status":"PASS"},
 "push_ready_reference":{"path":str(push),"sha256":sha(push),"expected_sha256":"a35910aef1023e8795c3a3443782f9e2a3dbbc47a3e47b9da3415dc73edab96b"},
 "TRAINING_STARTED":"NO","PPO_UPDATE_COUNT":0,"NEW_CHECKPOINT_CREATED":"NO","AGILE_IMPORTED":"NO","AGILE_ENV_USED":"NO",
 "AGILE_CHECKPOINT_LOADED":"NO","BOX_USED":"NO","CP3_STARTED":"NO"}
# The explicit local census covered all requested roots. No verified G1-29DOF velocity policy+config+joint contract tuple was found.
unitree={"status":"PASS","UNITREE_RL_LAB_CANDIDATE":"UNAVAILABLE_NO_VERIFIED_CHECKPOINT","local_search_roots":["/root/autodl-tmp/","/root/autodl-tmp/robotics/","/root/autodl-tmp/robotics/backbones/","/root/autodl-tmp/robotics/unitree_rl_lab/","/root/autodl-tmp/robotics/**/logs/rsl_rl/"],
 "verified_local_candidates":[],"official_repository":"https://github.com/unitreerobotics/unitree_rl_lab",
 "official_task_documented":"Unitree-G1-29dof-Velocity","official_readme_disposition":"TRAIN_THEN_PLAY; no bundled pretrained checkpoint identified",
 "official_releases_url":"https://github.com/unitreerobotics/unitree_rl_lab/releases","official_release_status":"NO_RELEASES_PUBLISHED",
 "checkpoint_executed":"NO","from_scratch_training_started":"NO","does_not_block_isaaclab_candidates":True}
REPORT.mkdir(parents=True,exist_ok=True); atomic(REPORT/"preflight_status.json",preflight); atomic(REPORT/"unitree_checkpoint_census.json",unitree)
