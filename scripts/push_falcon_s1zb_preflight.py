#!/usr/bin/env python3
"""Offline frozen-constraint preflight for S1Z-B H/F references.

This script intentionally does not launch Isaac, PPO, or a training worker.
It selects the requested H trajectory from the S1Z-A near-0.3 set and checks
whether both frozen source standoff priors admit the required dynamic leg-safe
minimum within the only allowed +/- 0.03 m adjustment.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


FLEXED_D1_ID = "20260331000237_1_1776135754_with_contact"
DYNAMIC_LEG_SAFE_STANDOFF_M = 0.276076
LOCAL_STANDOFF_ADJUSTMENT_M = 0.03


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s1za-root", required=True, type=Path)
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def as_float(row: dict, name: str) -> float:
    return float(row[name])


def as_bool(row: dict, name: str) -> bool:
    return str(row[name]).strip().lower() in {"1", "true", "yes"}


def source_summary(row: dict) -> dict:
    fields = (
        "trajectory_id", "source_npz", "active_segment_start_frame",
        "active_segment_end_frame", "active_segment_duration_s",
        "active_speed_threshold_mps", "bilateral_contact_ratio_active",
        "high_edge_like", "high_edge_like_frame_ratio", "object_forward_speed_mps",
        "object_vy_B_mps", "object_wz_B_radps", "pelvis_standoff_m",
        "left_wrist_height_normalized", "right_wrist_height_normalized",
        "left_top_edge_distance_normalized", "right_top_edge_distance_normalized",
        "hand_separation_m", "torso_relative_pelvis_pitch_deg",
        "left_elbow_angle_deg", "right_elbow_angle_deg",
    )
    return {field: row[field] for field in fields}


def feasibility(row: dict) -> dict:
    prior = as_float(row, "pelvis_standoff_m")
    allowed = (prior - LOCAL_STANDOFF_ADJUSTMENT_M, prior + LOCAL_STANDOFF_ADJUSTMENT_M)
    legal = (max(allowed[0], DYNAMIC_LEG_SAFE_STANDOFF_M), allowed[1])
    return {
        "source_pelvis_standoff_m": prior,
        "allowed_local_adjustment_m": LOCAL_STANDOFF_ADJUSTMENT_M,
        "allowed_standoff_interval_m": list(allowed),
        "dynamic_leg_safe_d_min_m": DYNAMIC_LEG_SAFE_STANDOFF_M,
        "safe_intersection_interval_m": list(legal),
        "feasible": legal[0] <= legal[1],
        "required_adjustment_to_d_min_m": DYNAMIC_LEG_SAFE_STANDOFF_M - prior,
        "adjustment_limit_violation_m": max(0.0, DYNAMIC_LEG_SAFE_STANDOFF_M - allowed[1]),
    }


def main() -> int:
    args = parse_args()
    s1za_root, run_root = args.s1za_root.resolve(), args.run_root.resolve()
    summary = json.loads((s1za_root / "s1za_cluster_summary.json").read_text())
    with (s1za_root / "s1za_per_trajectory_posture.csv").open(newline="") as stream:
        rows = {row["trajectory_id"]: row for row in csv.DictReader(stream)}
    near = summary["five_stable_bilateral_trajectories_speed_closest_to_0p3"]
    missing = [entry["trajectory_id"] for entry in near if entry["trajectory_id"] not in rows]
    if missing or FLEXED_D1_ID not in rows:
        write_json(run_root / "s1zb_reference_preflight.json", {
            "status": "FAIL", "reason": "S1ZA_SOURCE_ROWS_MISSING", "missing": missing,
        })
        print("S1ZB_REFERENCE_CONTRACT=FAIL", flush=True)
        return 2
    high_edge = [rows[entry["trajectory_id"]] for entry in near if as_bool(rows[entry["trajectory_id"]], "high_edge_like")]
    if not high_edge:
        write_json(run_root / "s1zb_reference_preflight.json", {
            "status": "FAIL", "reason": "NO_HIGH_EDGE_NEAR_0P3_SOURCE",
        })
        print("S1ZB_REFERENCE_CONTRACT=FAIL", flush=True)
        return 2
    # Ordered exactly by the frozen selection statement: sustained bilateral
    # contact first, then low lateral/yaw motion, with speed proximity only a
    # final tie-breaker among the already near-0.3 S1ZA set.
    h_row = min(
        high_edge,
        key=lambda row: (
            -as_float(row, "bilateral_contact_ratio_active"),
            -as_float(row, "active_segment_duration_s"),
            abs(as_float(row, "object_vy_B_mps")),
            abs(as_float(row, "object_wz_B_radps")),
            abs(as_float(row, "object_forward_speed_mps") - 0.3),
            row["trajectory_id"],
        ),
    )
    f_row = rows[FLEXED_D1_ID]
    references = {
        "H": {
            "label": "HIGH_EDGE_NEAR030",
            "selection": "S1ZA near-0.3 list -> HIGH_EDGE_LIKE -> maximum bilateral active duration -> min |vy_B| -> min |wz_B|",
            "source": source_summary(h_row),
            "retarget_contract": {
                "copy_as_priors_only": ["wrist_object_relative_pose", "pelvis_standoff", "hand_separation", "torso_pelvis_relative_orientation", "joint_q_warm_start"],
                "surface_yz_mapping": "normalized source local surface coordinates mapped to the 1.40 x 0.70 x 0.80 m destination rear face",
                "no_absolute_object_dimension_copy": True,
                "primary_rear_palm_contact_z_max_m": 0.75,
            },
            "standoff_feasibility": feasibility(h_row),
        },
        "F": {
            "label": "FLEXED_D1",
            "selection": "frozen explicit D1 real representative trajectory",
            "source": source_summary(f_row),
            "retarget_contract": {
                "copy_as_priors_only": ["wrist_object_relative_pose", "pelvis_standoff", "hand_separation", "torso_pelvis_relative_orientation", "joint_q_warm_start"],
                "surface_yz_mapping": "normalized source local surface coordinates mapped to the 1.40 x 0.70 x 0.80 m destination rear face",
                "no_absolute_object_dimension_copy": True,
                "primary_rear_palm_contact_z_max_m": 0.75,
            },
            "standoff_feasibility": feasibility(f_row),
        },
    }
    all_feasible = all(value["standoff_feasibility"]["feasible"] for value in references.values())
    result = {
        "status": "PASS" if all_feasible else "FAIL",
        "stage": "S1Z-B",
        "mode": "offline_frozen_reference_preflight",
        "s1za_root": str(s1za_root),
        "references": references,
        "decision": {
            "training_authorized": all_feasible,
            "reason": "Both H and F must admit an allowed standoff satisfying dynamic d_min before their fixed-contact geometry, images, or PPO can begin.",
            "prohibited_work_not_started": ["Isaac", "PPO", "retarget_optimization", "posture_search", "physics_change", "contact_attachment"],
        },
    }
    write_json(run_root / "s1zb_reference_preflight.json", result)
    lines = [
        "# S1Z-B frozen reference preflight", "",
        "No Isaac, PPO, retarget optimization, posture search, or contact attachment was started.", "",
        "## Selected sources", "",
        "- H: `{}`.".format(h_row["trajectory_id"]),
        "- F: `{}`.".format(f_row["trajectory_id"]), "",
        "## Feasibility", "",
    ]
    for label in ("H", "F"):
        item = references[label]["standoff_feasibility"]
        lines.append(
            "- {}: prior={:.6f} m, allowed=[{:.6f}, {:.6f}] m, d_min={:.6f} m, feasible={}.".format(
                label, item["source_pelvis_standoff_m"], *item["allowed_standoff_interval_m"],
                item["dynamic_leg_safe_d_min_m"], item["feasible"],
            )
        )
    if not all_feasible:
        item = references["F"]["standoff_feasibility"]
        lines.extend([
            "", "## Stop", "",
            "F has no allowed standoff that reaches d_min: its maximum permitted value is {:.6f} m, which is {:.6f} m below d_min.".format(item["allowed_standoff_interval_m"][1], item["adjustment_limit_violation_m"]),
            "S1Z-B requires both H and F to pass fixed-contact geometry before training; therefore no image, Isaac rollout, tmux, or PPO pilot is authorized under the frozen contract.",
        ])
    (run_root / "s1zb_preflight_report.md").write_text("\n".join(lines) + "\n")
    print("S1ZB_REFERENCE_CONTRACT=" + ("PASS" if all_feasible else "FAIL"), flush=True)
    return 0 if all_feasible else 2


if __name__ == "__main__":
    raise SystemExit(main())
