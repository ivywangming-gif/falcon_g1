#!/usr/bin/env python3
"""Create the frozen, auditable S1 campaign root before detached launch."""
from __future__ import annotations
import argparse, hashlib, json, subprocess, sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FALCON = Path('/root/autodl-tmp/robotics/falcon_sandbox/FALCON')
ONNX = FALCON/'sim2real/models/falcon/g1_29dof.onnx'
EXPECTED = '8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0'

def sha(p):
 h=hashlib.sha256();
 with p.open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()
def put(p,v):
 p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(v,indent=2,sort_keys=True)+'\n')
def main():
 p=argparse.ArgumentParser(); p.add_argument('--run-root',type=Path,required=True); a=p.parse_args(); r=a.run_root.resolve(); r.mkdir(parents=True,exist_ok=True)
 contract = subprocess.run([sys.executable, str(REPO/'scripts/push_falcon_s1_contract.py'), '--run-root', str(r)], check=False)
 if contract.returncode != 0: raise SystemExit('STATIC_S1_CONTRACT_FAIL')
 onnx_sha=sha(ONNX)
 if onnx_sha != EXPECTED: raise SystemExit('FROZEN_OFFICIAL_ONNX_SHA_MISMATCH')
 lower=Path('/root/autodl-tmp/robotics/runs/stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/lower_actor_recovered.pt'); upper=lower.parent/'upper_actor_recovered.pt'
 if not lower.is_file() or not upper.is_file(): raise SystemExit('RECOVERED_ACTOR_MISSING')
 try:
  git_sha=subprocess.check_output(['git','-C',str(REPO),'rev-parse','HEAD'],text=True).strip()
 except Exception: git_sha='UNKNOWN_DIRTY_WORKTREE'
 put(r/'provenance.json',{'stage':'PUSH_FALCON_S1_3H','repo_git_head':git_sha,'official_falcon_commit':'a967a6d8494f57777cf8d266a644ac8e45833301','official_onnx':str(ONNX),'official_onnx_sha256':onnx_sha,'recovered_lower':str(lower),'recovered_lower_sha256':sha(lower),'recovered_upper':str(upper),'recovered_upper_sha256':sha(upper),'critic':'fresh','optimizer':'fresh','no_onnx_freeze':True,'num_envs_selected':2048,'num_envs_selection_reason':'512/1024/2048 all finite and no OOM/contact overflow; 2048 highest throughput at ~34.5k physics-steps/s with ample GPU headroom','physics_dt_s':0.005,'decimation':4,'action_scale':0.25,'target_box_twist_B':[0.3,0.0,0.0],'runtime_source_truth':'Isaac Sim / Isaac Lab on RTX5090; no VOFA/planner/high-level-policy path'})
 put(r/'resolved_config.yaml',{'campaign':'PUSH_FALCON_S1_3H','num_envs':2048,'episode_length_s':8.0,'physics':{'dt_s':0.005,'decimation':4,'control_dt_s':0.02,'device':'cuda:0'},'box':{'dimensions_m':[1.4,0.7,0.8],'mass_kg':5.0,'friction':0.15,'dynamic':True,'kinematic':False,'collision':True,'attach':False,'ghost':False,'synthetic_ee_force':False},'command_box_twist_B':[0.3,0.0,0.0],'template':'REAR_BIMANUAL_STRAIGHT','actor_observation_dim':660,'official_actor_prefix_dim':575,'history_length':5,'critic_observation_dim':1024,'actor_lr':1e-5,'critic_lr':3e-4,'hard_timeout_s':9900,'videos':['baseline_official_init.mp4','best_push_falcon_s1.mp4','last_push_falcon_s1.mp4'],'checkpoint_interval':250,'eval_interval':250})
 # Keep the frozen preflight contracts beside the campaign even if the worker
 # is interrupted before its first observation/reward write.
 try:
  sys.path.insert(0, str(REPO/'src'))
  from falcon_g1.s1_push_training import schema_payload, schema_sha256
  put(r/'observation_schema.json', schema_payload())
  put(r/'reward_contract.json', {'primary':['reward_box_vx','reward_box_vy','reward_box_wz'],'shared_task_reward':{'lower':True,'upper':True},'box_twist_frame':'BOX_BODY_FRAME','command':[0.3,0.0,0.0],'schema_sha256':schema_sha256()})
 except Exception as exc:
  raise SystemExit(f'S1_SCHEMA_FREEZE_FAIL:{exc}')
 put(r/'training_status.json',{'status':'PREPARED','campaign':'PUSH_FALCON_S1_3H','num_envs':2048,'hard_timeout_s':9900})
 print(f'RUN_ROOT={r}'); print('PREPARE=PASS')
if __name__=='__main__': main()
