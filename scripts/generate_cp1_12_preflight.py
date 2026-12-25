#!/usr/bin/env python3
"""Generate immutable CP1.12 launch config and provenance (no simulator)."""
from __future__ import annotations
import argparse, hashlib, json, subprocess, time
from pathlib import Path

from falcon_g1.cp1_12_command_adapter import ADAPTER_OBSERVATION_SCHEMA, ADAPTER_OBSERVATION_SCHEMA_SHA256, parse_official_command_contract
from falcon_g1.lower_actor_v2 import DEFAULT_OFFICIAL_ONNX, file_sha256

REPO=Path(__file__).resolve().parents[1]
OFFICIAL_CONFIG=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/config/env/decoupled_locomotion_stand_height_waist_wbc_ma_diff_force.yaml")
def git(*args,cwd=REPO): return subprocess.check_output(["git",*args],cwd=cwd,text=True).strip()
def atomic(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True); temporary=path.with_suffix(path.suffix+".tmp"); temporary.write_text(json.dumps(payload,indent=2,sort_keys=True)+"\n"); temporary.replace(path)
def main():
    parser=argparse.ArgumentParser(); parser.add_argument("--run-root",type=Path,required=True); args=parser.parse_args(); contract=parse_official_command_contract(OFFICIAL_CONFIG)
    resolved={"phase":"CP1_12_FALCON_RECURRENT_COMMAND_ADAPTER_100","policy":"RECURRENT_3D_FALCON_COMMAND_ADAPTER","actor_observation":ADAPTER_OBSERVATION_SCHEMA,"actor_observation_schema_sha256":ADAPTER_OBSERVATION_SCHEMA_SHA256,"command_contract":contract.as_dict(),"network":["Linear(27,128)","ELU","GRUCell(128,128)","Linear(128,128)","ELU","Linear(128,3)_ZERO_INIT"],"actor_output_dim":3,"actor_lr":1e-4,"critic_lr":3e-4,"action_std":.05,"ppo":{"clip":.10,"gamma":.99,"lambda":.95,"epochs":3,"minibatches":4},"num_envs":512,"num_steps_per_env":128,"max_updates":100,"max_env_steps":6553600,"checkpoint_at":[10,25,50,75,100],"evaluation_at":[25,50,100],"s0_settle_steps":20,"s1_ramp_steps":20,"episode_length_min_s":12.0,"command_duration_s":[2.5,4.0],"box_used":False,"force_curriculum_used":False,"old_joint_residual_loaded":False,"agile_imported":False}
    provenance={"created_unix":time.time(),"git_branch":git("branch","--show-current"),"git_head":git("rev-parse","HEAD"),"official_falcon_onnx":str(DEFAULT_OFFICIAL_ONNX),"official_falcon_sha256":file_sha256(DEFAULT_OFFICIAL_ONNX),"official_command_config":str(OFFICIAL_CONFIG),"official_command_config_sha256":hashlib.sha256(OFFICIAL_CONFIG.read_bytes()).hexdigest(),"falcon_lower_frozen":True,"falcon_upper_frozen":True,"alternative_backbone_used":False,"cp1_11_campaign_continued":False,"historical_conclusions":{"CP1_10O_CLASSIFICATION":"CANDIDATE_C_NO_LEARNING","FALCON_LOWER_JOINT_RESIDUAL_STOP":"YES","I12_RESUME_AUTHORIZED":"NO","I12_PROMOTION_AUTHORIZED":"NO","C4_RESUME_AUTHORIZED":"NO","C4_PROMOTION_AUTHORIZED":"NO"}}
    atomic(args.run_root/"resolved_config.json",resolved); atomic(args.run_root/"provenance.json",provenance)
    atomic(REPO/"reports/cp1_12/preflight_status.json",{"status":"PASS","training_started":False,"run_root":str(args.run_root),"resolved_config":resolved,"provenance":provenance,"frontend_tests":"PENDING_FINAL_RUN"})
    return 0
if __name__=="__main__": raise SystemExit(main())
