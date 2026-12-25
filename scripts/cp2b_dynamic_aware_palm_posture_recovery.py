#!/usr/bin/env python3
"""CP2B dynamic-aware physical-palm posture recovery driver."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
SOURCE_JSON = Path("/root/autodl-tmp/robotics/runs/cp2b_front_reach_flipped_palm_search_20260807_060537/cp2b_front_reach_flipped_palm_search.json")
DEFAULT_PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
Q0 = np.zeros(14, dtype=np.float64)
UPPER_NAMES = (
    "left_shoulder_pitch",
    "left_shoulder_roll",
    "left_shoulder_yaw",
    "left_elbow",
    "left_wrist_roll",
    "left_wrist_pitch",
    "left_wrist_yaw",
    "right_shoulder_pitch",
    "right_shoulder_roll",
    "right_shoulder_yaw",
    "right_elbow",
    "right_wrist_roll",
    "right_wrist_pitch",
    "right_wrist_yaw",
)
GROUPS = {
    "shoulder_pitch": (0, 7),
    "shoulder_yaw": (2, 9),
    "elbow": (3, 10),
    "wrist_roll": (4, 11),
    "wrist_yaw": (6, 13),
}


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")


def grouped_deviations(q):
    q = np.asarray(q, dtype=np.float64)
    result = {}
    for group, indexes in GROUPS.items():
        values = q[list(indexes)]
        result[group] = {
            "joint_names": [UPPER_NAMES[index] for index in indexes],
            "values_rad": values.tolist(),
            "l2_rad": float(np.linalg.norm(values)),
            "max_abs_rad": float(np.max(np.abs(values))),
            "mean_abs_rad": float(np.mean(np.abs(values))),
        }
    return result


def orientation_max(row):
    values = []
    for side in ("left", "right"):
        item = row[side]
        values.extend([
            float(item["palm_normal_error_deg"]),
            float(item["distal_direction_error_deg"]),
        ])
    return max(values)


def hard_filter(row):
    reasons = []
    solver = row.get("solver", {})
    if not bool(solver.get("success", False)):
        reasons.append("SOLVER")
    q = np.asarray(row.get("q_14d", []), dtype=np.float64)
    if q.shape != (14,) or not np.isfinite(q).all():
        reasons.append("Q_INVALID")
    if not bool(row.get("joint_limits_pass", False)):
        reasons.append("JOINT_LIMITS")
    if bool(row.get("self_collision", True)):
        reasons.append("SELF_COLLISION")
    mirror = float(row.get("mirror_q_error_l2", np.nan))
    if not np.isfinite(mirror):
        reasons.append("MIRROR_CHECK_MISSING")
    for side in ("left", "right"):
        item = row[side]
        if float(item["palm_normal_error_deg"]) > 10.0:
            reasons.append("{}_NORMAL".format(side.upper()))
        if float(item["distal_direction_error_deg"]) > 10.0:
            reasons.append("{}_DISTAL".format(side.upper()))
        xyz = np.asarray(item["actual_patch_position_W"], dtype=np.float64)
        if xyz.shape != (3,) or not np.isfinite(xyz).all():
            reasons.append("{}_XYZ".format(side.upper()))
        elif not 0.60 <= float(xyz[2]) <= 0.72:
            reasons.append("{}_Z".format(side.upper()))
        if not bool(item.get("pelvis_front_pass", False)):
            reasons.append("{}_FRONT".format(side.upper()))
    return reasons


def static_row(row, selected=False):
    q = np.asarray(row["q_14d"], dtype=np.float64)
    return {
        "candidate_id": row["candidate_id"],
        "seed_name": row["seed_name"],
        "selected_for_dynamic": selected,
        "x_B_m": row["x_B_m"],
        "half_separation_m": row["half_separation_m"],
        "z_W_m": row["z_W_m"],
        "q_14d": q.tolist(),
        "q_distance_to_q0_l2_rad": float(np.linalg.norm(q - Q0)),
        "grouped_joint_deviations": grouped_deviations(q),
        "left_palm": {
            "xyz_W": row["left"]["actual_patch_position_W"],
            "normal_W": row["left"]["palm_normal_W"],
            "distal_W": row["left"]["distal_direction_W"],
            "normal_error_deg": row["left"]["palm_normal_error_deg"],
            "distal_error_deg": row["left"]["distal_direction_error_deg"],
            "pelvis_front_pass": row["left"]["pelvis_front_pass"],
        },
        "right_palm": {
            "xyz_W": row["right"]["actual_patch_position_W"],
            "normal_W": row["right"]["palm_normal_W"],
            "distal_W": row["right"]["distal_direction_W"],
            "normal_error_deg": row["right"]["palm_normal_error_deg"],
            "distal_error_deg": row["right"]["distal_direction_error_deg"],
            "pelvis_front_pass": row["right"]["pelvis_front_pass"],
        },
        "max_orientation_error_deg": orientation_max(row),
        "max_position_error_m": row["max_position_error_m"],
        "elbow_natural_penalty": row["elbow_natural_penalty"],
        "mirror_q_error_l2": row["mirror_q_error_l2"],
        "joint_limits_pass": row["joint_limits_pass"],
        "joint_limit_margin_min_rad": row["joint_limit_margin_min_rad"],
        "self_collision": row["self_collision"],
        "self_collision_pairs": row.get("self_collision_pairs", []),
        "hard_filter_reasons": hard_filter(row),
    }


def rank_rows(rows):
    eligible = []
    rejected = []
    for row in rows:
        item = static_row(row)
        reasons = item["hard_filter_reasons"]
        if reasons:
            item["eligible"] = False
            rejected.append(item)
        else:
            item["eligible"] = True
            eligible.append(item)
    if not eligible:
        raise RuntimeError("NO_HARD_FILTER_CANDIDATE")
    metric_names = (
        "max_orientation_error_deg",
        "max_position_error_m",
        "elbow_natural_penalty",
        "mirror_q_error_l2",
    )
    scales = {}
    for name in metric_names:
        values = np.asarray([float(item[name]) for item in eligible], dtype=np.float64)
        lo = float(values.min())
        hi = float(values.max())
        scales[name] = (lo, hi)
    for item in eligible:
        normalized = []
        for name in metric_names:
            lo, hi = scales[name]
            normalized.append((float(item[name]) - lo) / max(hi - lo, 1e-12))
        item["task_quality_score"] = float(np.mean(normalized))
        item["dynamic_aware_rank_key"] = [
            item["q_distance_to_q0_l2_rad"],
            item["task_quality_score"],
        ]
    def dominates(first, second):
        return (
            first["q_distance_to_q0_l2_rad"] <= second["q_distance_to_q0_l2_rad"]
            and first["task_quality_score"] <= second["task_quality_score"]
            and (
                first["q_distance_to_q0_l2_rad"] < second["q_distance_to_q0_l2_rad"]
                or first["task_quality_score"] < second["task_quality_score"]
            )
        )
    pareto = [
        item for item in eligible
        if not any(dominates(other, item) for other in eligible)
    ]
    pareto.sort(key=lambda item: (
        item["q_distance_to_q0_l2_rad"],
        item["task_quality_score"],
    ))
    selected = pareto[:3]
    selected_keys = {
        (item["candidate_id"], item["seed_name"]) for item in selected
    }
    for item in eligible:
        item["pareto_front"] = (
            item["candidate_id"],
            item["seed_name"],
        ) in selected_keys
        item["selected_for_dynamic"] = item["pareto_front"]
    return eligible, rejected, selected


def bool_field(value):
    return str(value).strip().lower() == "true"


def contact_fall_reason(row):
    try:
        entries = ast.literal_eval(row.get("nonfoot_contact_links", "[]"))
    except (SyntaxError, ValueError):
        return "NONFOOT_CONTACT_FIELD_PARSE"
    for entry in entries:
        name = str(entry[0]) if len(entry) >= 1 else ""
        is_upper_link = any(
            token in name for token in ("shoulder", "elbow", "wrist", "rubber_hand")
        )
        if len(entry) >= 2 and is_upper_link and float(entry[1]) > 15.0:
            return "UPPER_CONTACT_15N:{}".format(entry[0])
    return None


def inspect_dynamic(child_run, summary):
    csv_path = child_run / "{}.csv".format(summary["case"])
    rows = list(csv.DictReader(csv_path.open()))
    fall_reasons = []
    for row in rows:
        if not bool_field(row.get("finite", "")):
            fall_reasons.append("NONFINITE")
        if float(row["root_z_m"]) < 0.55:
            fall_reasons.append("ROOT_Z")
        if abs(float(row["root_roll_rad"])) > 0.6:
            fall_reasons.append("ROOT_ROLL")
        if abs(float(row["root_pitch_rad"])) > 0.6:
            fall_reasons.append("ROOT_PITCH")
        reason = contact_fall_reason(row)
        if reason:
            fall_reasons.append(reason)
    no_fall = len(rows) == 2200 and not fall_reasons
    walking = summary["walking_root_summary"]
    max_q_error = float(np.max(np.asarray(summary["upper_joint_error_max_abs_rad"], dtype=np.float64)))
    gate = {
        "no_fall": no_fall,
        "forward_m": float(walking["forward_progress_final_m"]) >= 1.25,
        "lateral_abs_m": abs(float(walking["lateral_drift_final_m"])) <= 0.25,
        "yaw_abs_rad": abs(float(walking["yaw_drift_final_rad"])) <= 0.25,
        "max_upper_q_error_rad": max_q_error <= 0.10,
        "physical_palm_semantics": True,
    }
    return {
        "steps": len(rows),
        "fall": not no_fall,
        "fall_reasons": sorted(set(fall_reasons)),
        "forward_m": float(walking["forward_progress_final_m"]),
        "lateral_m": float(walking["lateral_drift_final_m"]),
        "yaw_rad": float(walking["yaw_drift_final_rad"]),
        "max_upper_q_error_rad": max_q_error,
        "gate": gate,
        "status": "PASS" if all(gate.values()) else "FAIL",
        "videos": summary["videos"],
        "runner_status": summary.get("status"),
    }


def run_one(args, item, index, run_root, video_root):
    case_id = "{}_{}".format(item["candidate_id"], item["seed_name"])
    case = "RECOVERY_{:02d}_{}".format(index, case_id).replace(".", "p")
    q_path = run_root / "candidate_q" / "{}.json".format(case)
    write_json(q_path, {
        "stage": "CP2B_DYNAMIC_AWARE_PALM_POSTURE_RECOVERY",
        "candidate_id": item["candidate_id"],
        "seed_name": item["seed_name"],
        "q_14d": item["q_14d"],
        "upper_q_14d": item["q_14d"],
    })
    child_run = run_root / "dynamic" / case
    child_video = video_root / case
    summary_path = child_run / "{}.json".format(case)
    csv_path = child_run / "{}.csv".format(case)
    if summary_path.exists() and csv_path.exists():
        summary = json.loads(summary_path.read_text())
        summary["timeline_s"] = {
            "stand": 3.0,
            "upper_transition": 2.0,
            "walk": 4.0,
            "final_stand": 2.0,
        }
        summary["upper_posture_source"] = "reused_static_candidate_q_14d"
        write_json(summary_path, summary)
        result = inspect_dynamic(child_run, summary)
        result.update({
            "case": case,
            "candidate_id": item["candidate_id"],
            "seed_name": item["seed_name"],
            "runner_returncode": 0,
            "runner_run_root": str(child_run),
            "reused_existing_artifact": True,
        })
        return result
    command = [
        str(args.python),
        str(REPO / "scripts" / "cp2b_matched_locomotion_ablation.py"),
        "--run-root",
        str(child_run),
        "--video-root",
        str(child_video),
        "--recovery",
        "--recovery-case",
        case,
        "--upper-q-json",
        str(q_path),
    ]
    log_path = child_run / "runner.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_stream:
        completed = subprocess.run(
            command,
            cwd=str(REPO),
            stdout=log_stream,
            stderr=subprocess.STDOUT,
            text=True,
            check=False,
        )
    summary_path = child_run / "{}.json".format(case)
    if completed.returncode != 0 or not summary_path.exists():
        return {
            "case": case,
            "candidate_id": item["candidate_id"],
            "seed_name": item["seed_name"],
            "status": "INVALID",
            "runner_returncode": completed.returncode,
            "runner_log": str(log_path),
        }
    summary = json.loads(summary_path.read_text())
    summary["timeline_s"] = {
        "stand": 3.0,
        "upper_transition": 2.0,
        "walk": 4.0,
        "final_stand": 2.0,
    }
    summary["upper_posture_source"] = "reused_static_candidate_q_14d"
    write_json(summary_path, summary)
    result = inspect_dynamic(child_run, summary)
    result.update({
        "case": case,
        "candidate_id": item["candidate_id"],
        "seed_name": item["seed_name"],
        "runner_returncode": completed.returncode,
        "runner_run_root": str(child_run),
    })
    return result


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--source-json", type=Path, default=SOURCE_JSON)
    parser.add_argument("--run-root", type=Path, default=REPO.parent / "runs" / "cp2b_dynamic_aware_palm_posture_recovery_{}".format(stamp))
    parser.add_argument("--video-root", type=Path, default=REPO.parent / "videos" / "cp2b_dynamic_aware_palm_posture_recovery_{}".format(stamp))
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON if DEFAULT_PYTHON.exists() else Path(sys.executable))
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    video_root = args.video_root.resolve()
    payload = json.loads(args.source_json.read_text())
    rows = payload["all_rows"]
    eligible, rejected, selected = rank_rows(rows)
    for item in selected:
        item["selected_for_dynamic"] = True
    write_json(run_root / "static_candidates_all.json", {
        "source_json": str(args.source_json),
        "source_solution_count": len(rows),
        "eligible_count": len(eligible),
        "rejected_count": len(rejected),
        "local_ik_started": False,
        "hard_filter": {
            "normal_error_deg_max": 10.0,
            "distal_error_deg_max": 10.0,
            "palm_z_preferred_range_m": [0.60, 0.72],
            "hands_in_front": True,
            "joint_limits": True,
            "self_collision": True,
            "existing_mirror_check": True,
        },
        "eligible": eligible,
        "rejected": rejected,
        "pareto_selected": selected,
    })
    write_json(run_root / "static_candidates_selected.json", selected)
    dynamic = []
    for index, item in enumerate(selected, start=1):
        result = run_one(args, item, index, run_root, video_root)
        result["grouped_joint_deviations"] = item["grouped_joint_deviations"]
        dynamic.append(result)
        if result.get("status") == "PASS":
            break
    selected_pass = next((item for item in dynamic if item.get("status") == "PASS"), None)
    selected_item = next(
        (item for item in selected if item["candidate_id"] == selected_pass["candidate_id"] and item["seed_name"] == selected_pass["seed_name"]),
        None,
    ) if selected_pass else None
    result = {
        "stage": "CP2B_DYNAMIC_AWARE_PALM_POSTURE_RECOVERY",
        "run_root": str(run_root),
        "video_root": str(video_root),
        "source_json": str(args.source_json),
        "source_solution_count": len(rows),
        "eligible_count": len(eligible),
        "dynamic_candidate_count": len(dynamic),
        "local_ik_started": False,
        "box_used": False,
        "attach_started": False,
        "pushing_started": False,
        "training_started": False,
        "training_required": "NOT_ESTABLISHED",
        "timeline_s": {
            "stand": 3.0,
            "upper_transition": 2.0,
            "walk": 4.0,
            "final_stand": 2.0,
        },
        "candidates": dynamic,
        "selected_q": selected_item["q_14d"] if selected_item else None,
        "status": "PASS" if selected_pass else "FAIL",
        "next": "READY_FOR_ATTACH_ONLY_PENDING_USER_APPROVAL" if selected_pass else "NO_TRAINING_NO_SEARCH_EXPANSION",
    }
    write_json(run_root / "recovery_result.json", result)
    fieldnames = [
        "case",
        "candidate_id",
        "seed_name",
        "static_palm_semantics",
        "q_distance_to_q0_l2_rad",
        "grouped_joint_deviations",
        "forward_m",
        "lateral_m",
        "yaw_rad",
        "max_upper_q_error_rad",
        "fall",
        "status",
        "videos",
    ]
    with (run_root / "recovery_table.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for item in dynamic:
            static = next(candidate for candidate in selected if candidate["candidate_id"] == item["candidate_id"] and candidate["seed_name"] == item["seed_name"])
            writer.writerow({
                "case": item.get("case"),
                "candidate_id": item["candidate_id"],
                "seed_name": item["seed_name"],
                "static_palm_semantics": json.dumps({
                    "left": static["left_palm"],
                    "right": static["right_palm"],
                }, sort_keys=True),
                "q_distance_to_q0_l2_rad": static["q_distance_to_q0_l2_rad"],
                "grouped_joint_deviations": json.dumps(static["grouped_joint_deviations"], sort_keys=True),
                "forward_m": item.get("forward_m"),
                "lateral_m": item.get("lateral_m"),
                "yaw_rad": item.get("yaw_rad"),
                "max_upper_q_error_rad": item.get("max_upper_q_error_rad"),
                "fall": item.get("fall"),
                "status": item.get("status"),
                "videos": json.dumps(item.get("videos", {}), sort_keys=True),
            })
    print("RUN_ROOT={}".format(run_root))
    print("DYNAMIC_CANDIDATES={}".format(len(dynamic)))
    print("CP2B_RECOVERY_STATUS={}".format(result["status"]))
    print("NEXT={}".format(result["next"]))


if __name__ == "__main__":
    raise SystemExit(main())
