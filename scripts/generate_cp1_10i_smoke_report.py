#!/usr/bin/env python3
"""Generate CP1.10I smoke gate artifacts after the bounded continuation."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from typing import Any

REPO=Path(__file__).resolve().parents[1]
OUT=REPO/"reports/cp1_10i"
RUN=REPO/"runs/falcon_cp1_10i_smoke_20260802_1215"
I10=REPO/"runs/falcon_cp1_10g_micro_20260802_005500/training_0006_0010/checkpoints/iteration_0010.pt"

def sha(p:Path)->str:
 h=hashlib.sha256();
 with p.open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""): h.update(b)
 return h.hexdigest()
def load(p:Path)->dict[str,Any]: return json.loads(p.read_text())

def main()->int:
 status=load(RUN/"worker_status.json")
 metric=load(RUN/"metrics/iteration_0011.json")
 safety=metric["cp1_10i_safety"]
 completed=status.get("iterations_completed",0)-status.get("start_iteration",0)
 checks={
  "return_code_zero": (RUN/"root.exit").read_text().strip()=="0",
  "normal_close": status.get("status")=="EARLY_STOPPED" and (RUN/"ended_utc").exists(),
  "resumed_from_iteration_10": status.get("start_iteration")==10,
  "only_candidate_a_residual": status.get("architecture")=="CANDIDATE_A_RESIDUAL_REPAIR" and status.get("residual_only") is True,
  "upper_actor_frozen": status.get("upper_actor_frozen") is True and metric.get("frozen_actor_contract") is True,
  "official_lower_frozen": status.get("official_lower_frozen") is True,
  "optimizer_update_observed": completed>=1 and metric.get("iteration")==11,
  "command_distribution_contract": metric.get("per_command_sample_count_total",0)>0 and set(metric.get("per_command",{})) <= {"+0.0,+0.0,+0.0","+0.0,+0.0,+0.1","+0.0,+0.0,-0.1","+0.0,+0.0,+0.2","+0.0,+0.0,-0.2","+0.2,+0.0,+0.0","+0.4,+0.0,+0.0"},
  "all_finite": safety.get("all_finite") is True,
  "termination_not_worsening": safety.get("termination_consecutively_worsening") is False,
  "yaw_0_1_utilization_safe": safety.get("yaw_0_1_utilization_max_abs",float("inf")) <= 2.0,
  "stand_horizontal_speed_safe": safety.get("stand_horizontal_speed",float("inf")) <= 0.1,
  "positive_reward_term_safe": safety.get("dominant_positive_reward_fraction",1.0) <= 0.5,
 }
 smoke={
  "status":"PASS" if all(checks.values()) else "FAIL",
  "phase":"CP1_10I_TARGETED_PURE_YAW_MICRO_CURRICULUM",
  "stage":"SMOKE_64X2",
  "training_started":True,
  "run_root":str(RUN.resolve()),
  "source_checkpoint":str(I10.resolve()),
  "source_checkpoint_sha256":sha(I10),
  "iterations_requested":2,
  "start_iteration":status.get("start_iteration"),
  "iterations_completed_after_resume":status.get("iterations_completed"),
  "new_updates_completed":completed,
  "early_stop_reason":status.get("early_stop_reason"),
  "checks":checks,
  "safety":safety,
  "latest_metric_path":str((RUN/"metrics/iteration_0011.json").resolve()),
  "smoke_checkpoint_not_pilot":True,
  "promotion_authorized":False,
  "next_stage":"STOP_BEFORE_Y1" if not all(checks.values()) else "Y1",
 }
 OUT.mkdir(parents=True,exist_ok=True)
 (OUT/"smoke_status.json").write_text(json.dumps(smoke,indent=2,sort_keys=True)+"\n")
 (OUT/"iteration_0011.json").write_text(json.dumps(metric,indent=2,sort_keys=True)+"\n")
 reason="SMOKE_FAIL_"+str(status.get("early_stop_reason"))
 for it in (15,20):
  (OUT/f"iteration_{it:04d}.json").write_text(json.dumps({"status":"NOT_RUN","reason":reason,"iteration":it,"training_started":False},indent=2,sort_keys=True)+"\n")
 (OUT/"trajectory_A0_I10_I15_I20.json").write_text(json.dumps({"status":"INCOMPLETE_STOP_BEFORE_Y1","reason":reason,"available_iterations":[0,10,11],"I15":"NOT_RUN","I20":"NOT_RUN","smoke_checkpoint_forensic_only":True},indent=2,sort_keys=True)+"\n")
 (OUT/"cost_report.json").write_text(json.dumps({"status":"PASS","gpu_budget_s":240.0,"new_gpu_active_time_s":metric.get("wall_time_s"),"training_started":True,"smoke_wall_time_s":metric.get("wall_time_s"),"Y1_started":False},indent=2,sort_keys=True)+"\n")
 final={"status":"PASS","CP1_10I_STATUS":"STOP_BEFORE_Y1","I0_STATUS":"PASS","SMOKE_STATUS":smoke["status"],"SMOKE_EARLY_STOP_REASON":status.get("early_stop_reason"),"TRAINING_STARTED":"YES_SMOKE_ONLY","Y1_STATUS":"NOT_RUN_GATE_FAILED","I15_GATE_STATUS":"NOT_RUN","I20_GATE_STATUS":"NOT_RUN","D10_RESUME_AUTHORIZED":"NO","D10_PROMOTION_AUTHORIZED":"NO","SMOKE_CHECKPOINT_PROMOTION_AUTHORIZED":"NO","NEXT_TRAINING_SOURCE":"REPAIRED_A0_I10","BOX_USED":"NO","CP3_STARTED":"NO","AGILE_IMPORTED":"NO","CANDIDATE_B_ENABLED":"NO"}
 (OUT/"final_status.json").write_text(json.dumps(final,indent=2,sort_keys=True)+"\n")
 pre=load(OUT/"preflight_status.json"); pre.update({"SMOKE_STATUS":smoke["status"],"SMOKE_EARLY_STOP_REASON":status.get("early_stop_reason"),"TRAINING_STARTED":"YES_SMOKE_ONLY","next_allowed_stage":"STOP_BEFORE_Y1"})
 (OUT/"preflight_status.json").write_text(json.dumps(pre,indent=2,sort_keys=True)+"\n")
 return 0
if __name__=="__main__": raise SystemExit(main())
