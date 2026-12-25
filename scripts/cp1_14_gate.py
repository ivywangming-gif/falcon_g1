#!/usr/bin/env python3
"""CP1.14 update-100 native precision gate over the nine baseline cases."""
from __future__ import annotations
import json, statistics, sys
from pathlib import Path

CASES=["stand","vx_pos_0.1","vx_neg_0.1","yaw_pos_0.1","yaw_neg_0.1","vx_pos_0.2","vx_neg_0.2","yaw_pos_0.2","yaw_neg_0.2"]
CORE=CASES[1:5]

def main():
    import argparse
    ap=argparse.ArgumentParser(); ap.add_argument("--baseline-dir",required=True); ap.add_argument("--student-dir",required=True); ap.add_argument("--output",required=True); args=ap.parse_args()
    bdir=Path(args.baseline_dir); sdir=Path(args.student_dir); rows=[]
    for case in CASES:
        b=json.loads((bdir/f"{case}.json").read_text()); s=json.loads((sdir/f"{case}.json").read_text())
        improvement=1.0-float(s.get("command_error_norm",float("nan")))/float(b.get("command_error_norm",float("nan")))
        rows.append({"case":case,"baseline":b,"student":s,"command_error_improvement":improvement})
    by={x["case"]:x for x in rows}; non=[by[x] for x in CORE]
    direction={x["case"]: bool(x["student"].get("actual_mean",[0,0,0])[0] * x["student"].get("command",[0,0,0])[0] > 0 if abs(x["student"].get("command",[0,0,0])[0])>0 else x["student"].get("actual_mean",[0,0,0])[2] * x["student"].get("command",[0,0,0])[2] > 0) for x in non}
    improvements=[x["command_error_improvement"] for x in non]
    stand=by["stand"]
    all_finite=all(x["baseline"].get("finite",False) and x["student"].get("finite",False) for x in rows)
    no_term_regression=all(x["student"].get("termination_events",999999) <= x["baseline"].get("termination_events",-1) for x in rows)
    student_teacher_hashes=all(x["student"].get("teacher_lower_sha256") for x in rows if x["student"].get("status")=="PASS")
    action_p99=max((x["student"].get("action_delta_p99",float("inf")) for x in rows),default=float("inf"))
    criteria={"all_finite":all_finite,"no_termination_regression":no_term_regression,"stand_safe":stand["student"].get("termination_events",999999)<=stand["baseline"].get("termination_events",-1),"all_core_directions":all(direction.values()),"median_core_error_improvement_ge_15":statistics.median(improvements)>=0.15,"core_cases_improved_ge_3":sum(x>=0 for x in improvements)>=3,"vx_pos_0.1_lateral_drift_improved_ge_20":1.0-abs(non[0]["student"].get("straight_lateral_drift",0))/max(abs(non[0]["baseline"].get("straight_lateral_drift",0)),1e-9)>=0.20,"vx_pos_0.1_yaw_drift_improved_ge_20":1.0-abs(non[0]["student"].get("straight_yaw_drift",0))/max(abs(non[0]["baseline"].get("straight_yaw_drift",0)),1e-9)>=0.20,"stand_drift_not_worse_10":abs(stand["student"].get("integrated_x_y_yaw",[0,0,0])[0])<=1.1*max(abs(stand["baseline"].get("integrated_x_y_yaw",[0,0,0])[0]),1e-9),"action_delta_p99_le_025":action_p99<=0.25,"teacher_hashes_present":student_teacher_hashes}
    # Drift and hash checks are kept explicit even when evaluator fields are unavailable.
    drift_fields_available=all("straight_lateral_drift" in x["baseline"] and "straight_yaw_drift" in x["baseline"] for x in non)
    criteria["vx_pos_0.1_lateral_drift_improved_ge_20"] = drift_fields_available and criteria["vx_pos_0.1_lateral_drift_improved_ge_20"]
    criteria["vx_pos_0.1_yaw_drift_improved_ge_20"] = drift_fields_available and criteria["vx_pos_0.1_yaw_drift_improved_ge_20"]
    hard=all(criteria[k] for k in ("all_finite","no_termination_regression","stand_safe","action_delta_p99_le_025","teacher_hashes_present"))
    learning=all(criteria[k] for k in ("all_core_directions","median_core_error_improvement_ge_15","core_cases_improved_ge_3","vx_pos_0.1_lateral_drift_improved_ge_20","vx_pos_0.1_yaw_drift_improved_ge_20","stand_drift_not_worse_10"))
    passed=hard and learning
    payload={"status":"PASS" if passed else "FAIL","classification":"NATIVE_PRECISION_100_PROMISING" if passed else "NATIVE_PRECISION_100_NO_LEARNING","gate_pass":passed,"criteria":criteria,"direction":direction,"median_core_error_improvement":statistics.median(improvements),"core_cases_improved":sum(x>=0 for x in improvements),"action_delta_p99_max":action_p99,"rows":rows,"overnight_authorized":passed}
    Path(args.output).write_text(json.dumps(payload,indent=2)+"\n"); return 0 if passed else 1
if __name__=="__main__": raise SystemExit(main())
