#!/usr/bin/env python3
"""Frozen CP1.14Y1 progress metric and autoscale contract helpers."""
from __future__ import annotations
import hashlib, json, os, shutil
from pathlib import Path

CASES = ("stand", "vx_pos_0.1", "vx_neg_0.1", "yaw_pos_0.1", "yaw_neg_0.1", "vx_pos_0.2", "vx_neg_0.2", "yaw_pos_0.2", "yaw_neg_0.2")
CORE = ("vx_pos_0.1", "vx_neg_0.1", "yaw_pos_0.1", "yaw_neg_0.1")
COMMAND_EXPOSURE_WARNING = "COMMAND_EXPOSURE_WARNING"
MOTION = ("vx_pos_0.1", "vx_neg_0.1", "yaw_pos_0.1", "yaw_neg_0.1", "vx_pos_0.2", "vx_neg_0.2", "yaw_pos_0.2", "yaw_neg_0.2")
COMMANDS = {"stand": (0.0, 0.0, 0.0), "vx_pos_0.1": (0.1, 0.0, 0.0), "vx_neg_0.1": (-0.1, 0.0, 0.0), "yaw_pos_0.1": (0.0, 0.0, 0.1), "yaw_neg_0.1": (0.0, 0.0, -0.1), "vx_pos_0.2": (0.2, 0.0, 0.0), "vx_neg_0.2": (-0.2, 0.0, 0.0), "yaw_pos_0.2": (0.0, 0.0, 0.2), "yaw_neg_0.2": (0.0, 0.0, -0.2)}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(tmp, path)


def frozen_payload(payload: dict) -> dict:
    value = dict(payload)
    value.pop("artifact_sha256", None)
    value["artifact_sha256"] = hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return value


def axis_index(case: str) -> int | None:
    if case.startswith("vx_"):
        return 0
    if case.startswith("yaw_"):
        return 2
    return None


def primary_bias(case: str, row: dict) -> list[float]:
    if axis_index(case) is None:
        return []
    command = COMMANDS[case][axis_index(case)]
    return [abs(float(x) - command) for x in row["command_axis_mean_per_env"]]


def normalized_bias(case: str, row: dict) -> list[float]:
    if axis_index(case) is None:
        return []
    command = abs(COMMANDS[case][axis_index(case)])
    return [x / max(command, 0.1) for x in primary_bias(case, row)]


def case_score(case: str, row: dict) -> float | None:
    if axis_index(case) is None:
        return None
    values = normalized_bias(case, row)
    return sorted(values)[len(values) // 2] if values else None


def direction_pass(case: str, row: dict) -> bool:
    axis = axis_index(case)
    command = COMMANDS[case][axis]
    return sum((float(x) * command) > 0.0 for x in row["command_axis_mean_per_env"]) >= 3


def progress_report(student_dir: Path, teacher_dir: Path, update: int, checkpoint: Path, checkpoint_sha: str, exposure_warning: dict | None = None) -> dict:
    rows = {}
    for case in CASES:
        student = json.loads((student_dir / f"{case}.json").read_text())
        teacher = json.loads((teacher_dir / f"{case}.json").read_text())
        rows[case] = {
            "primary_score": case_score(case, student),
            "primary_bias_per_env": normalized_bias(case, student),
            "teacher_primary_bias_per_env": normalized_bias(case, teacher),
            "majority_env_improved": sum(a < b for a, b in zip(normalized_bias(case, student), normalized_bias(case, teacher))) >= 3 if axis_index(case) is not None else None,
            "direction_pass": direction_pass(case, student) if axis_index(case) is not None else None,
            "student_finite": bool(student.get("finite")),
            "student_non_timeout_terminations": int(sum(student.get(k, 0) for k in ("root_height_terminations", "orientation_terminations", "illegal_contact_terminations", "other_terminations"))),
            "teacher_non_timeout_terminations": int(sum(teacher.get(k, 0) for k in ("root_height_terminations", "orientation_terminations", "illegal_contact_terminations", "other_terminations"))),
            "stand_translation_drift": student.get("translation_drift_per_env") if case == "stand" else None,
            "stand_yaw_drift": student.get("yaw_drift_abs_per_env") if case == "stand" else None,
            "vx_pos_0.1_yaw_drift": student.get("yaw_drift_abs_per_env") if case == "vx_pos_0.1" else None,
            "lower_action_delta_p99": student.get("lower_action_delta_p99"),
            "lower_action_delta_max": student.get("lower_action_delta_max"),
            "upper_action_delta_max": student.get("upper_action_delta_max"),
            "torque_saturation_fraction": student.get("torque_saturation_fraction"),
            "root_height_min": student.get("root_height_min"),
        }
    core_scores = [rows[c]["primary_score"] for c in CORE]
    motion_scores = [rows[c]["primary_score"] for c in MOTION]
    core_teacher = [sorted(rows[c]["teacher_primary_bias_per_env"])[len(rows[c]["teacher_primary_bias_per_env"]) // 2] for c in CORE]
    core_improved = sum(bool(rows[c]["majority_env_improved"]) for c in CORE)
    motion_improved = sum(bool(rows[c]["majority_env_improved"]) for c in MOTION)
    report = {
        "metric_name": "CP1_14Y_PROGRESS_METRIC_V1", "update": update, "checkpoint": str(checkpoint), "checkpoint_sha256": checkpoint_sha,
        "core_primary_score": sorted(core_scores)[len(core_scores) // 2], "all_motion_primary_score": sorted(motion_scores)[len(motion_scores) // 2],
        "core_teacher_primary_score": sorted(core_teacher)[len(core_teacher) // 2], "majority_env_improved_count": motion_improved,
        "core_majority_env_improved_count": core_improved, "core_direction_pass_count": sum(rows[c]["direction_pass"] for c in CORE),
        "stand_translation_drift": sorted(rows["stand"]["stand_translation_drift"])[len(rows["stand"]["stand_translation_drift"]) // 2],
        "stand_yaw_drift": sorted(rows["stand"]["stand_yaw_drift"])[len(rows["stand"]["stand_yaw_drift"]) // 2],
        "vx_pos_0.1_yaw_drift": sorted(rows["vx_pos_0.1"]["vx_pos_0.1_yaw_drift"])[len(rows["vx_pos_0.1"]["vx_pos_0.1_yaw_drift"]) // 2],
        "lower_action_delta_p99": max(float(rows[c]["lower_action_delta_p99"]) for c in CASES), "lower_action_delta_max": max(float(rows[c]["lower_action_delta_max"]) for c in CASES),
        "upper_action_delta_max": max(float(rows[c]["upper_action_delta_max"]) for c in CASES), "torque_saturation_median": sorted(float(rows[c]["torque_saturation_fraction"]) for c in CASES)[len(CASES)//2],
        "non_timeout_termination_count": sum(rows[c]["student_non_timeout_terminations"] for c in CASES), "finite": all(rows[c]["student_finite"] for c in CASES),
        "command_exposure": exposure_warning or {"status": "WARNING_NOT_IN_ROLLOUT_PATH", "hard_failure": False}, "cases": rows,
    }
    return report


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--teacher-root", type=Path, required=True)
    ap.add_argument("--model100", type=Path, required=True)
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--cp1x-root", type=Path, required=True)
    a = ap.parse_args(); root = a.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    import torch
    payload = torch.load(a.model100, map_location="cpu", weights_only=False)
    if int(payload.get("iter", -1)) != 100: raise RuntimeError("MODEL100_UPDATE_NOT_100")
    if sha256(a.model100) != "c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5": raise RuntimeError("MODEL100_SHA_MISMATCH")
    teacher_manifest = json.loads((a.teacher_root / "teacher_manifest.json").read_text())
    protocol = json.loads((a.teacher_root / "paired_protocol.json").read_text())
    if teacher_manifest.get("valid_cases") != 9 or protocol.get("metric_semantics_version") != "CP1.14X_PER_ENV_METRICS_V2": raise RuntimeError("CANONICAL_TEACHER_REUSE_FAILURE")
    if protocol.get("student_checkpoint_sha") != "c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5": raise RuntimeError("CANONICAL_BASELINE_CHECKPOINT_MISMATCH")
    teacher_dir = root / "evaluations/teacher"
    teacher_dir.mkdir(parents=True, exist_ok=True)
    for p in (a.teacher_root / "teacher").glob("*.json"): shutil.copy2(p, teacher_dir / p.name)
    shutil.copy2(a.teacher_root / "teacher_manifest.json", root / "evaluations/teacher_manifest.json")
    shutil.copy2(a.teacher_root / "paired_protocol.json", root / "evaluations/paired_protocol.json")
    adjudication = {"original_classification":"COMMAND_COVERAGE_OR_EXTRA_OBS_FAILURE","final_classification":"LEARNING_SIGNAL_HEALTHY_WITH_MARGINAL_CONTROL_STEP_EXPOSURE_IMBALANCE","decision":"PROCEED_UNCHANGED_TO_BOUNDED_UPDATE300","source_run":"/root/autodl-tmp/robotics/falcon-g1-access-push/runs/cp1_14y_signal_trace_20260803_105729","trace_model102_promotion_authorized":False,"command_sampler_change":"NONE","reward_change":"NONE","lr_change":"NONE","regularization_change":"NONE","policy_change":"NONE"}
    atomic_json(root / "y0_adjudication.json", adjudication)
    atomic_json(a.run_root.resolve().parents[1] / "reports/cp1_14y/y0_adjudication.json", adjudication)
    metric = frozen_payload({"metric_name":"CP1_14Y_PROGRESS_METRIC_V1","formula_version":"primary_axis_bias_abs_requested_normalized_v1","core_cases":list(CORE),"motion_cases":list(MOTION),"axis_denominator":"max(abs(requested_axis),0.1)","case_score":"median_over_4_envs","core_score":"median_of_4_core_case_scores","all_motion_score":"median_of_8_motion_case_scores","majority_env_improved":"at_least_3_of_4_strictly_below_teacher","direction_pass":"at_least_3_of_4_actual_axis_mean_times_command_positive","thresholds":{"non_worse_multiplier":1.03,"meaningful_improvement_multiplier":0.95,"autoscale_teacher_improvement":0.85,"autoscale_model100_improvement":0.92}})
    atomic_json(root / "progress_metric_v1.json", metric)
    baseline = progress_report(a.cp1x_root / "student", a.cp1x_root / "teacher", 100, a.model100, sha256(a.model100), {"status":"Y0_ADJUDICATED_WARNING","hard_failure":False})
    baseline["source"] = str(a.cp1x_root); atomic_json(root / "model100_progress_baseline.json", baseline)
    gate = frozen_payload({"gate_name":"CP1_14Y_AUTOSCALE_GATE_V1","formal_updates":[150,200,250,300],"hard_stop_conditions":["NaN/Inf","non-timeout termination","teacher/upper hash change","upper action delta tolerance","lower action delta p99 >0.25","checkpoint/optimizer resume failure","schema mismatch","command route mismatch","zero steady samples","two core direction failures","invalid evaluator artifact","canonical teacher mismatch"],"update300_requirements":["finite","non_timeout_termination=0","core_direction=4/4","core_majority_improved>=3","motion_majority_improved>=6","teacher_improvement>=15%","model100_improvement>=8%","250_to_300_non_worse","no_two_consecutive_gt3pct_regressions","stand_translation<=teacher*1.10","stand_yaw<=teacher*1.10","vx_pos_0.1_yaw<=teacher*1.10","lower_p99<=0.25","upper_delta_near_zero","route_pass","steady_samples","no_v2_contradiction"],"y2_target":1000})
    atomic_json(root / "autoscale_gate_v1.json", gate)
    provenance = {"official_onnx":str(a.onnx),"official_onnx_sha256":sha256(a.onnx),"model100":str(a.model100),"model100_sha256":sha256(a.model100),"model100_update":100,"y0_run":str(root.parent / "cp1_14y_signal_trace_20260803_105729"),"cp1_14x_run":str(a.cp1x_root),"canonical_teacher_source":str(a.teacher_root / "teacher"),"policy_route":"ONNX_INITIALIZED_NATIVE_LOWER_FINETUNE","observation_schema":"575/581/128","no_box":True,"no_force":True,"start_update":100,"bounded_target":300,"autoscale_target":1000}
    atomic_json(root / "provenance.json", provenance)
    return 0
if __name__ == "__main__": raise SystemExit(main())
