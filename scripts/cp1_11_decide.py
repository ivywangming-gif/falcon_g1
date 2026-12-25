#!/usr/bin/env python3
"""CPU-only Stage S/F gates and final CP1.11 backbone selection."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
REPO=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(REPO/"src"))
from falcon_g1.cp1_11_backbone import evaluate_stage, select_backbone
MODES=("native","neutral_upper","push_ready_upper")
def load(path): return json.loads(path.read_text()) if path.exists() else None
def atomic(path,payload):
 path.parent.mkdir(parents=True,exist_ok=True); tmp=path.with_suffix(path.suffix+".tmp"); tmp.write_text(json.dumps(payload,indent=2,sort_keys=True,allow_nan=False)+"\n"); tmp.replace(path)
p=argparse.ArgumentParser(); p.add_argument("--run-root",type=Path,required=True); p.add_argument("--phase",choices=("stage_s","final"),required=True); p.add_argument("--unitree-status",required=True); a=p.parse_args()
if a.phase=="stage_s":
 gates={}
 for mode in MODES:
  report=load(a.run_root/"stage_s"/mode/f"{mode}.json")
  gates[mode]=evaluate_stage(report,"S") if report else {"status":"FAIL","stage":"S","candidate_mode":mode,"reason":"MISSING_REPORT"}
 payload={"status":"PASS","gates":gates,"passed_candidates":[m for m,g in gates.items() if g["status"]=="PASS"],"unitree_checkpoint_status":a.unitree_status}
 atomic(a.run_root/"stage_s_gates.json",payload); (a.run_root/"stage_s_passed.txt").write_text("\n".join(payload["passed_candidates"])+("\n" if payload["passed_candidates"] else ""))
else:
 s_payload=load(a.run_root/"stage_s_gates.json") or {"gates":{}}; s_gates=s_payload["gates"]; f_gates={}; f_reports={}
 for mode in MODES:
  report=load(a.run_root/"stage_f"/mode/f"{mode}.json")
  if report:
   f_reports[mode]=report; f_gates[mode]=evaluate_stage(report,"F")
  else: f_gates[mode]={"status":"NOT_RUN","stage":"F","candidate_mode":mode,"reason":"STAGE_S_NOT_PASSED"}
 decision=select_backbone(s_gates,f_gates,f_reports,a.unitree_status)
 payload={**decision,"CP1_10O_CLASSIFICATION":"CANDIDATE_C_NO_LEARNING","FALCON_LOWER_MODIFICATION_STOP":"YES",
  "I12_RESUME_AUTHORIZED":"NO","I12_PROMOTION_AUTHORIZED":"NO","C4_PROMOTION_AUTHORIZED":"NO",
  "TRAINING_STARTED":"NO","PPO_UPDATE_COUNT":0,"NEW_CHECKPOINT_CREATED":"NO","AGILE_IMPORTED":"NO",
  "AGILE_ENV_USED":"NO","AGILE_CHECKPOINT_LOADED":"NO","BOX_USED":"NO","CP3_STARTED":"NO",
  "stage_s_gates":s_gates,"stage_f_gates":f_gates,"candidate_stage_s":{m:load(a.run_root/"stage_s"/m/f"{m}.json") for m in MODES},
  "candidate_stage_f":{m:f_reports.get(m) for m in MODES}}
 atomic(a.run_root/"final_selection.json",payload)
 lines=["# CP1.11 Alternative Backbone Decisive Census","",f"selection={payload['selection']}",f"next_action={payload['next_action']}",
        f"passed_stage_s={','.join(payload['passed_stage_s']) or 'NONE'}",f"passed_stage_f={','.join(payload['passed_stage_f']) or 'NONE'}","",
        "TRAINING_STARTED=NO; PPO_UPDATE_COUNT=0; NEW_CHECKPOINT_CREATED=NO.","FALCON_LOWER_MODIFICATION_STOP=YES; automatic_next_stage_started=NO."]
 (a.run_root/"final_selection.md").write_text("\n".join(lines)+"\n")
 report_root=REPO/"reports/cp1_11"; report_root.mkdir(parents=True,exist_ok=True)
 atomic(report_root/"final_selection.json",payload); (report_root/"final_selection.md").write_text((a.run_root/"final_selection.md").read_text())
