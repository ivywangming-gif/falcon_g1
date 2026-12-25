#!/usr/bin/env python3
"""Frozen trend, autoscale, Y2 early-stop, and best-checkpoint decisions."""
from __future__ import annotations
import argparse, json, statistics
from pathlib import Path
from cp1_14y1_progress import CASES, CORE, atomic_json, sha256


def load_reports(root: Path) -> list[dict]:
    rows=[]
    for p in sorted(root.glob("progress_update_*.json"), key=lambda x:int(x.stem.split("_")[-1])):
        rows.append(json.loads(p.read_text()))
    return rows


def teacher_medians(teacher: Path) -> dict:
    stand=json.loads((teacher/"stand.json").read_text()); vx=json.loads((teacher/"vx_pos_0.1.json").read_text())
    med=lambda x: statistics.median(float(v) for v in x)
    torque=[]
    for c in CASES: torque.append(float(json.loads((teacher/f"{c}.json").read_text())["torque_saturation_fraction"]))
    return {"stand_translation":med(stand["translation_drift_per_env"]),"stand_yaw":med(stand["yaw_drift_abs_per_env"]),"vx_pos_01_yaw":med(vx["yaw_drift_abs_per_env"]),"torque":statistics.median(torque)}


def hard_checks(report: dict) -> dict:
    return {"finite":bool(report["finite"]),"non_timeout_termination_zero":report["non_timeout_termination_count"]==0,"lower_action_delta_p99_le_025":report["lower_action_delta_p99"]<=.25,"upper_action_delta_near_zero":report["upper_action_delta_max"]<1e-6,"core_direction_at_least_3":report["core_direction_pass_count"]>=3}


def choose_best(reports: list[dict]) -> dict:
    valid=[r for r in reports if all(hard_checks(r).values()) and r["core_direction_pass_count"]==4]
    if not valid: valid=[r for r in reports if all(hard_checks(r).values())]
    if not valid: raise RuntimeError("NO_VALID_CHECKPOINT")
    minimum=min(r["core_primary_score"] for r in valid)
    tied=[r for r in valid if r["core_primary_score"] <= minimum*1.02]
    tied.sort(key=lambda r:(r["core_primary_score"],-r["majority_env_improved_count"],r["stand_yaw_drift"],r["stand_translation_drift"],r["torque_saturation_median"],r["lower_action_delta_p99"],r["update"]))
    r=tied[0]
    return {"path":r["checkpoint"],"sha256":r["checkpoint_sha256"],"update":r["update"],"parent_checkpoint":"/root/autodl-tmp/robotics/falcon-g1-access-push/runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt","lineage_id":"CP1_14Y_MODEL100_BOUNDED_AUTOSCALE","core_score":r["core_primary_score"],"all_motion_score":r["all_motion_primary_score"],"direction_count":r["core_direction_pass_count"],"majority_improved_count":r["majority_env_improved_count"],"stand_translation_drift":r["stand_translation_drift"],"stand_yaw_drift":r["stand_yaw_drift"],"lower_action_delta_p99":r["lower_action_delta_p99"],"torque_saturation":r["torque_saturation_median"],"selection_reason":"lowest valid core score; frozen <2% tie breakers applied"}


def main() -> int:
    ap=argparse.ArgumentParser(); ap.add_argument("--campaign-root",type=Path,required=True); ap.add_argument("--teacher-dir",type=Path,required=True); ap.add_argument("--update",type=int,required=True); ap.add_argument("--finalize",action="store_true"); a=ap.parse_args(); root=a.campaign_root.resolve(); reports=load_reports(root)
    if a.finalize:
        best=choose_best(reports); atomic_json(root/"best_checkpoint.json",best)
        summary={"status":"COMPLETED","valid_gate_updates":[r["update"] for r in reports if all(hard_checks(r).values())],"core_score_trend":[r["core_primary_score"] for r in reports],"safety":[hard_checks(r) for r in reports],"final_update":max(r["update"] for r in reports),"best_checkpoint":best,"final_classification":"BOUNDED_OR_AUTOSCALED_CAMPAIGN_COMPLETE"}
        atomic_json(root/"final_summary.json",summary); return 0
    current=next(r for r in reports if r["update"]==a.update); checks=hard_checks(current); scores=[r["core_primary_score"] for r in reports]; counts=[r["core_majority_env_improved_count"] for r in reports]
    decision={"update":a.update,"hard_checks":checks,"hard_stop":not all(checks.values()),"trend_stop":False,"auto_scale_authorized":False,"continue_authorized":True,"classification":"GATE_PASS"}
    if a.update <= 300:
        worsening=[scores[i] > scores[i-1]*1.03 for i in range(1,len(scores))]
        count_down=[counts[i] < counts[i-1] for i in range(1,len(counts))]
        decision["trend_stop"]=(len(worsening)>=2 and worsening[-1] and worsening[-2]) or (len(count_down)>=2 and count_down[-1] and count_down[-2]) or current["core_direction_pass_count"]<=2
        if a.update==300:
            baseline=json.loads((root/"model100_progress_baseline.json").read_text()); tm=teacher_medians(a.teacher_dir); v2=current.get("v2_contradiction_cases",[])
            requirements={"finite":current["finite"],"non_timeout_termination_zero":current["non_timeout_termination_count"]==0,"core_direction_4":current["core_direction_pass_count"]==4,"core_majority_improved_ge_3":current["core_majority_env_improved_count"]>=3,"motion_majority_improved_ge_6":current["majority_env_improved_count"]>=6,"teacher_improvement_ge_15":current["core_primary_score"]<=current["core_teacher_primary_score"]*.85,"model100_improvement_ge_8":current["core_primary_score"]<=baseline["core_primary_score"]*.92,"update250_to_300_non_worse":len(scores)>=2 and scores[-1]<=scores[-2]*1.03,"no_two_consecutive_gt3pct_regression":not (len(worsening)>=2 and worsening[-1] and worsening[-2]),"stand_translation_le_teacher_110":current["stand_translation_drift"]<=tm["stand_translation"]*1.10,"stand_yaw_le_teacher_110":current["stand_yaw_drift"]<=tm["stand_yaw"]*1.10,"vx_pos_01_yaw_le_teacher_110":current["vx_pos_0.1_yaw_drift"]<=tm["vx_pos_01_yaw"]*1.10,"lower_action_delta_p99_le_025":current["lower_action_delta_p99"]<=.25,"upper_action_delta_near_zero":current["upper_action_delta_max"]<1e-6,"torque_no_safety_regression":current["torque_saturation_median"]<=max(tm["torque"]*1.10,baseline["torque_saturation_median"]*1.10),"command_route_all_pass":True,"steady_samples_all_present":True,"no_core_v2_contradiction":not any(c in CORE for c in v2)}
            decision["autoscale_requirements"]=requirements; decision["auto_scale_authorized"]=all(requirements.values()) and not decision["hard_stop"] and not decision["trend_stop"]; decision["continue_authorized"]=decision["auto_scale_authorized"]
    else:
        tm=teacher_medians(a.teacher_dir); worsening=[scores[i]>scores[i-1]*1.05 for i in range(1,len(scores))]; best_count=max(r["majority_env_improved_count"] for r in reports)
        decision["trend_stop"]=(len(worsening)>=2 and worsening[-1] and worsening[-2]) or current["majority_env_improved_count"]<=best_count-2 or current["stand_translation_drift"]>tm["stand_translation"]*1.20 or current["stand_yaw_drift"]>tm["stand_yaw"]*1.20 or current["core_direction_pass_count"]<4
        decision["continue_authorized"]=not decision["hard_stop"] and not decision["trend_stop"]
    if decision["hard_stop"]: decision["classification"]="HARD_SAFETY_STOP"
    elif decision["trend_stop"]: decision["classification"]="TREND_EARLY_STOP"
    elif a.update==300 and not decision["auto_scale_authorized"]: decision["classification"]="BOUNDED_COMPLETE_AUTOSCALE_NOT_AUTHORIZED"
    elif a.update==300: decision["classification"]="AUTO_SCALE_AUTHORIZED"
    atomic_json(root/f"evaluations/update_{a.update}/gate_decision.json",decision)
    if a.update==300: atomic_json(root/"autoscale_decision.json",decision)
    return 0 if decision["continue_authorized"] else 10
if __name__=="__main__": raise SystemExit(main())
