#!/usr/bin/env python3
"""Freeze the CP1.14X paired protocol and provenance before Isaac starts."""
from __future__ import annotations

import hashlib
import json
import subprocess
from pathlib import Path

from cp1_14v_artifact_contract import atomic_write_json
from cp1_14x_metrics import METRIC_SEMANTICS_VERSION

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
CHECKPOINT = REPO / "runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt"
TEACHER_RUN = REPO / "runs/cp1_14w_teacher_artifact_repaired_20260803_091622"
CASES = ["stand","vx_pos_0.1","vx_neg_0.1","yaw_pos_0.1","yaw_neg_0.1","vx_pos_0.2","vx_neg_0.2","yaw_pos_0.2","yaw_neg_0.2"]
COMMANDS = {"stand":(0.0,0.0,0.0),"vx_pos_0.1":(0.1,0.0,0.0),"vx_neg_0.1":(-0.1,0.0,0.0),"yaw_pos_0.1":(0.0,0.0,0.1),"yaw_neg_0.1":(0.0,0.0,-0.1),"vx_pos_0.2":(0.2,0.0,0.0),"vx_neg_0.2":(-0.2,0.0,0.0),"yaw_pos_0.2":(0.0,0.0,0.2),"yaw_neg_0.2":(0.0,0.0,-0.2)}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    import argparse
    parser=argparse.ArgumentParser(); parser.add_argument("--run-root",type=Path,required=True); args=parser.parse_args(); root=args.run_root.resolve(); root.mkdir(parents=True,exist_ok=True)
    resolved_config={"num_envs":4,"duration_s":10.0,"steady_start_s":1.0,"simulation_dt":0.005,"decimation":4,"control_dt":0.02,"deterministic":True,"no_box":True,"no_force":True,"domain_randomization":False,"action_latency":False,"fixed_command_routing":True,"robot_asset":".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"}
    config_sha=hashlib.sha256(json.dumps(resolved_config,sort_keys=True,separators=(",",":")).encode()).hexdigest()
    paired={"schema":"CP1_14X_PAIRED_PROTOCOL_V1","metric_semantics_version":METRIC_SEMANTICS_VERSION,"teacher_source":"CP1_14W_VALID_BASELINE_BUT_RERUN_FOR_V2","teacher_onnx_sha":sha(ONNX),"student_checkpoint_sha":sha(CHECKPOINT),"student_checkpoint":str(CHECKPOINT),"config_sha":config_sha,"num_envs":4,"duration_s":10.0,"steady_start_s":1.0,"control_dt":0.02,"seed_source":"new_frozen_canonical_seed_due_CP1_14W_seed_not_persisted","initialization_contract":"same_seed_case_command_config_for_adjacent_teacher_student_processes","cases":[{"case":name,"pair_id":f"cp1_14x_{name}","seed":35,"command":list(COMMANDS[name]),"config_sha":config_sha} for name in CASES]}
    atomic_write_json(root/"resolved_config.json",resolved_config); atomic_write_json(root/"paired_protocol.json",paired)
    provenance={"phase":"CP1_14X_CANONICAL_STUDENT_REEVALUATION_AND_METRIC_INTEGRITY","source_commit":subprocess.check_output(["git","-C",str(REPO),"rev-parse","HEAD"],text=True).strip(),"dirty_diff_stat":subprocess.check_output(["git","-C",str(REPO),"diff","--stat"],text=True),"official_falcon_commit":"a967a6d8494f57777cf8d266a644ac8e45833301","onnx_path":str(ONNX),"onnx_sha256":sha(ONNX),"model_100_path":str(CHECKPOINT),"model_100_sha256":sha(CHECKPOINT),"cp1_14w_source_run":str(TEACHER_RUN),"cp1_14w_manifest_sha256":sha(TEACHER_RUN/"teacher_baseline_manifest.json"),"training_command_route_path":str(REPO/"reports/cp1_14v/training_command_route.json"),"training_command_route_sha256":sha(REPO/"reports/cp1_14v/training_command_route.json"),"metric_semantics_version":METRIC_SEMANTICS_VERSION,"evaluator_source":str(REPO/"scripts/cp1_14_case_eval.py"),"evaluator_source_sha256":sha(REPO/"scripts/cp1_14_case_eval.py"),"config_sha256":config_sha,"training_started":False}
    atomic_write_json(root/"provenance.json",provenance)
    return 0


if __name__=="__main__": raise SystemExit(main())
