#!/usr/bin/env python3
"""CP2A5 one-variable offline distance scan.

Only the face-to-pelvis distance changes.  Each point uses the CP2A3 three
seed protocol and the CP2A4 full-wrist FK, limit, collision, and static gates.
No Isaac runtime, physical object, contact, or training is used here.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
CP2A3_JSON = Path("/root/autodl-tmp/robotics/runs/cp2a3_static_feasible_contact_pose_search_retry_20260806_065053/static_contact_pose_search.json")
CP2A4_RUN = Path("/root/autodl-tmp/robotics/runs/cp2a4_static_ik_zero_pass_forensic_20260806_073757_final3")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
BOX_DIMS_M = (1.20, 0.70, 0.80)
CONTACT_Z_M = 0.74
HALF_SEPARATION_M = 0.15
TIER_NAME = "TIER_A"
TIER_RANK = 0
TILT_DEG = 0.0
DISTANCES_M = (0.18, 0.21, 0.24, 0.27, 0.29)
SEED_NAMES = ("stable_stand_actual_14d", "nowrists_solution_plus_zero_wrists", "symmetric_bent_elbow_14d")
PHYSICAL_GATES = (
    "solver_success_pass", "finite_pass", "dual_position_pass", "palm_normal_pass",
    "joint_limits_pass", "self_collision_pass", "elbow_above_hand_pass", "forearm_angle_pass",
)
FULL_GATES = PHYSICAL_GATES + ("finger_direction_pass",)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def flatten_row(row: dict[str, Any]) -> dict[str, Any]:
    flattened = {}
    for key, value in row.items():
        flattened[key] = json.dumps(clean(value), sort_keys=True) if isinstance(value, (dict, list, tuple, np.ndarray)) else clean(value)
    return flattened


def write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    flattened = [flatten_row(row) for row in rows]
    fields = sorted(set().union(*(row.keys() for row in flattened))) if flattened else ["rank"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flattened)


def bool_value(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def correct_cp2a4_cumulative_statistics() -> dict[str, Any]:
    """Repair only the CP2A4 cumulative report chain from its saved CSV."""
    breakdown_path = CP2A4_RUN / "cp2a4_failure_gate_breakdown.json"
    breakdown_csv_path = CP2A4_RUN / "cp2a4_failure_gate_breakdown.csv"
    breakdown = json.loads(breakdown_path.read_text())
    rows = list(csv.DictReader(breakdown_csv_path.open(newline="")))
    original_order = ["solver_success", "finite", "joint_limits_pass", "self_collision_pass", "dual_position_pass", "palm_normal_pass", "finger_direction_pass", "elbow_above_hand_pass", "forearm_angle_pass"]
    physical_order = ["dual_position_pass", "palm_normal_pass", "joint_limits_pass", "self_collision_pass", "elbow_above_hand_pass", "forearm_angle_pass"]

    def cumulative(order: list[str]) -> dict[str, int]:
        return {"->".join(order[:index]): sum(all(bool_value(row.get(key, False)) for key in order[:index]) for row in rows) for index in range(1, len(order) + 1)}

    corrected_original = cumulative(original_order)
    corrected_physical = cumulative(physical_order)
    old_original = breakdown["breakdown"].get("cumulative", {}).get("original_order", {})
    old_physical = breakdown["breakdown"].get("cumulative", {}).get("physical_order", {})
    breakdown["breakdown"]["independent_gate_pass_count"]["finite"] = sum(bool_value(row.get("finite", False)) for row in rows)
    breakdown["breakdown"]["cumulative"] = {"original_order": corrected_original, "physical_order": corrected_physical}
    breakdown["statistics_correction"] = {
        "scope": "cumulative_report_fields_only",
        "source": str(breakdown_csv_path),
        "ik_modified": False,
        "thresholds_modified": False,
        "old_original_order": old_original,
        "corrected_original_order": corrected_original,
        "old_physical_order": old_physical,
        "corrected_physical_order": corrected_physical,
        "explanation": "The original audit JSON was produced before the finite field was persisted; the CSV contains the finite and gate booleans needed to recompute the chain.",
    }
    write_json(breakdown_path, breakdown)

    report_path = CP2A4_RUN / "cp2a4_forensic_report.md"
    report_lines = report_path.read_text().splitlines()
    if "## CP2A5 Statistics Correction" in report_lines:
        report_lines = report_lines[:report_lines.index("## CP2A5 Statistics Correction")]
    replaced = False
    for index, line in enumerate(report_lines):
        if line.startswith("Original cumulative:"):
            report_lines[index] = f"Original cumulative: {corrected_original}"
            replaced = True
    if not replaced:
        report_lines.extend(["", "## Statistics Correction", "", f"Original cumulative: {corrected_original}"])
    report_lines.extend([
        "",
        "## CP2A5 Statistics Correction",
        "",
        "The independent joint-limit count was already 270/270. The earlier zero at the cumulative joint-limit stage was a report-field error caused by the missing persisted finite field; this correction uses the saved CSV only. IK, thresholds, and saved q were not changed.",
    ])
    report_path.write_text("\n".join(report_lines) + "\n")

    manifest_path = CP2A4_RUN / "cp2a4_evidence_manifest.json"
    manifest = json.loads(manifest_path.read_text())
    for item in manifest.get("files", []):
        file_path = Path(item["path"])
        if file_path.exists():
            item["sha256"] = sha256(file_path)
    write_json(manifest_path, manifest)
    return {
        "independent_joint_limits": sum(bool_value(row.get("joint_limits_pass", False)) for row in rows),
        "independent_finite": sum(bool_value(row.get("finite", False)) for row in rows),
        "old_original_order": old_original,
        "corrected_original_order": corrected_original,
        "old_physical_order": old_physical,
        "corrected_physical_order": corrected_physical,
        "ik_modified": False,
        "thresholds_modified": False,
    }


def make_audit_row(cp3: Any, cp4: Any, solver: Any, q: np.ndarray, metadata: dict[str, Any], target: dict[str, Any], patches: dict[str, Any], seed_name: str, candidate_id: str) -> dict[str, Any]:
    row = {
        "candidate_id": candidate_id,
        "tier": TIER_NAME,
        "tier_rank": TIER_RANK,
        "solver_seed": seed_name,
        "d_m": target["d_m"],
        "contact_z_m": target["contact_z_m"],
        "half_separation_m": target["half_separation_m"],
        "finger_target_tilt_deg": target["finger_target_tilt_deg"],
        "palm_normal_target_W": target["desired_palm_normal_W"],
        "finger_direction_target_W": target["desired_finger_direction_W"],
        "finger_direction_solver_target_W": target["desired_finger_direction_target_W"],
        "left_contact_world_m": target["left_contact_world_m"],
        "right_contact_world_m": target["right_contact_world_m"],
        "q_upper_14d": q,
        "solver_success": bool(metadata.get("success", False)),
        "solver_return_status": metadata.get("return_status"),
        "hard_gate_pass": False,
    }
    audited = cp4.audit_saved_solution(solver, row, patches)
    audited.pop("original_gate_mismatch", None)
    audited["solver_success"] = bool(metadata.get("success", False))
    audited["solver_success_pass"] = audited["solver_success"]
    audited["finite_pass"] = bool(audited.get("finite", False))
    audited["solver_return_status"] = metadata.get("return_status")
    audited["solver_return_shape"] = metadata.get("solver_return_shape")
    audited["physical_gate_pass_count"] = sum(bool(audited[key]) for key in PHYSICAL_GATES)
    audited["full_gate_pass_count"] = sum(bool(audited[key]) for key in FULL_GATES)
    audited["physical_hard_gate_pass"] = all(bool(audited[key]) for key in PHYSICAL_GATES)
    audited["static_hard_gate_pass"] = all(bool(audited[key]) for key in FULL_GATES)
    audited["hard_gate_pass"] = audited["static_hard_gate_pass"]
    audited["self_collision"] = not bool(audited["self_collision_pass"])
    audited["joint_limit_margin"] = audited["global_joint_limit_margin_min"]
    audited["failed_gates"] = [key for key in FULL_GATES if not bool(audited[key])]
    audited["failure_count"] = len(audited["failed_gates"])
    audited["near_classification"] = "STATIC_PASS" if audited["static_hard_gate_pass"] else ("PHYSICAL_GATE_PASS_FINGER_FAIL" if audited["physical_hard_gate_pass"] else audited.get("near_classification"))
    return audited


def rank_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    def key(row: dict[str, Any]) -> tuple[Any, ...]:
        max_position = max(row["left_position_residual_m"], row["right_position_residual_m"])
        max_palm = max(row["left_palm_normal_error_deg"], row["right_palm_normal_error_deg"])
        max_finger = max(row["left_finger_direction_error_deg"], row["right_finger_direction_error_deg"])
        return (-int(row["physical_hard_gate_pass"]), -row["physical_gate_pass_count"], -int(row["finger_direction_pass"]), -row["full_gate_pass_count"], max_position, max_palm, max_finger, -row["global_joint_limit_margin_min"], row["d_m"], row["seed_id"])

    ranked = sorted(rows, key=key)
    for rank, row in enumerate(ranked, 1):
        row["physical_gate_rank"] = rank
    return ranked


def distance_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    result = []
    for d in DISTANCES_M:
        subset = [row for row in rows if abs(float(row["d_m"]) - d) < 1e-9]
        max_positions = [max(row["left_position_residual_m"], row["right_position_residual_m"]) for row in subset]
        mean_left_error = np.mean(np.asarray([row["left_position_error_xyz_root"] for row in subset]), axis=0)
        mean_right_error = np.mean(np.asarray([row["right_position_error_xyz_root"] for row in subset]), axis=0)
        result.append({
            "d_m": d,
            "count": len(subset),
            "best_candidate": min(subset, key=lambda row: max(row["left_position_residual_m"], row["right_position_residual_m"]))["solution_id"],
            "best_max_hand_position_residual_m": min(max_positions),
            "median_max_hand_position_residual_m": statistics.median(max_positions),
            "physical_hard_gate_pass_count": sum(row["physical_hard_gate_pass"] for row in subset),
            "static_hard_gate_pass_count": sum(row["static_hard_gate_pass"] for row in subset),
            "mean_left_position_error_xyz_root_m": mean_left_error,
            "mean_right_position_error_xyz_root_m": mean_right_error,
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)

    cp2a4_statistics = correct_cp2a4_cumulative_statistics()
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2a3_static_feasible_contact_pose_search as cp3
    import cp2a4_static_ik_zero_pass_forensic as cp4
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    from sim2real.utils.arm_ik.robot_arm_ik_g1_23dof import G1_29_ArmIK_NoWrists
    from falcon_g1.cp2_full_wrist_target_generator import resolve_contact_patch_frames

    input_payload = json.loads(CP2A3_JSON.read_text())
    patches = input_payload["contact_geometry_runtime"]
    if not cp4.same_tree(patches, resolve_contact_patch_frames(cp3.URDF)):
        raise RuntimeError("CP2A4_PATCH_RUNTIME_MISMATCH")
    config = {"ASSET_FILE": str(cp3.URDF), "ASSET_ROOT": str(cp3.URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    nowrist_solver = G1_29_ArmIK_NoWrists(Unit_Test=False, Visualization=False, robot_config=config)
    if full_solver.reduced_robot.model.nq != 14:
        raise RuntimeError("FULL_IK_OUTPUT_DIM_NOT_14")

    stable_seed, stable_source = cp3.load_stand_seed()
    bent_seed = cp3.build_bent_seed(full_solver.reduced_robot.model)
    rows: list[dict[str, Any]] = []
    seed_sources = {"stable_stand_actual_14d": stable_source, "symmetric_bent_elbow_14d": "CP2A3_DETERMINISTIC_BENT_SEED"}
    for d in DISTANCES_M:
        target = cp3.make_target(d, HALF_SEPARATION_M, CONTACT_Z_M, TILT_DEG, patches)
        nowrist_q, nowrist_meta = cp3.raw_solve(nowrist_solver, target["left_target_T_local"], target["right_target_T_local"], np.zeros(8, dtype=np.float64))
        nowrist_seed = cp3.map_nowrist_seed(nowrist_solver, nowrist_q, full_solver.reduced_robot.model) if nowrist_q.shape == (8,) else np.zeros(14, dtype=np.float64)
        seed_entries = (("stable_stand_actual_14d", stable_seed), ("nowrists_solution_plus_zero_wrists", nowrist_seed), ("symmetric_bent_elbow_14d", bent_seed))
        seed_sources["nowrists_solution_plus_zero_wrists"] = "CP2A3_NO_WRISTS_FULL_TARGET_SEED_PROTOCOL"
        candidate = cp3.candidate_id(d, CONTACT_Z_M, HALF_SEPARATION_M, TIER_NAME, TILT_DEG)
        for seed_name, seed in seed_entries:
            q, metadata = cp3.raw_solve(full_solver, target["left_target_T_local"], target["right_target_T_local"], seed)
            row = make_audit_row(cp3, cp4, full_solver, q, metadata, target, patches, seed_name, candidate)
            row["nowrists_seed_generation_solver_success"] = bool(nowrist_meta.get("success", False))
            row["nowrists_seed_generation_solver_status"] = nowrist_meta.get("return_status")
            row["box_geometry_m"] = BOX_DIMS_M
            row["box_rear_surface_xO_m"] = -0.60
            rows.append(row)

    ranked = rank_rows(rows)
    selected = next((row for row in ranked if row["static_hard_gate_pass"]), None)
    distance_stats = distance_summary(rows)
    d_values = np.asarray([item["d_m"] for item in distance_stats], dtype=np.float64)
    best_values = np.asarray([item["best_max_hand_position_residual_m"] for item in distance_stats], dtype=np.float64)
    slope = float(np.polyfit(d_values, best_values, 1)[0])
    best_d = float(distance_stats[int(np.argmin(best_values))]["d_m"])
    if slope > 1e-6 and best_d == min(DISTANCES_M):
        next_action = "仅继续减小 face-to-pelvis distance，围绕 d=0.18 m 以下做局部静态扫描。"
    elif slope < -1e-6 and best_d == max(DISTANCES_M):
        next_action = "仅继续增大 face-to-pelvis distance，围绕 d=0.29 m 以上做局部静态扫描。"
    else:
        next_action = f"仅围绕当前最佳 d={best_d:.2f} m 做更密的 face-to-pelvis distance 静态扫描。"
    status = "STATIC_FEASIBLE_CONTACT_POSE_FOUND" if selected else "NO_FEASIBLE_FIXED_PALM_POSE_IN_CURRENT_DISTANCE_SCAN"
    failure_counts: dict[str, int] = {}
    for row in rows:
        for gate in row["failed_gates"]:
            failure_counts[gate] = failure_counts.get(gate, 0) + 1

    scan_summary = {
        "stage": "CP2A5_MINIMAL_DISTANCE_STATIC_SCAN",
        "CP2A5_STATUS": status,
        "STATIC_PASS_COUNT": sum(row["static_hard_gate_pass"] for row in rows),
        "BEST_D": selected["d_m"] if selected else best_d,
        "BEST_CANDIDATE": selected["solution_id"] if selected else ranked[0]["solution_id"],
        "TRAINING_REQUIRED": "NOT_ESTABLISHED",
        "DYNAMIC_STARTED": "NO",
        "ISAAC_STARTED": "NO",
        "PHYSICAL_BOX_STARTED": "NO",
        "CP2B_STARTED": "NO",
        "official_falcon_head": OFFICIAL_COMMIT,
        "onnx": str(ONNX),
        "onnx_sha256": sha256(ONNX),
        "box_geometry_m": BOX_DIMS_M,
        "fixed_contact_z_m": CONTACT_Z_M,
        "fixed_half_separation_m": HALF_SEPARATION_M,
        "fixed_tier": TIER_NAME,
        "fixed_tilt_deg": TILT_DEG,
        "distance_values_m": DISTANCES_M,
        "full_wrist_ik_solve_count": len(rows),
        "no_wrist_seed_preparation_count": len(DISTANCES_M),
        "seed_names": SEED_NAMES,
        "seed_sources": seed_sources,
        "static_thresholds": cp4.STATIC_THRESHOLDS,
        "physical_gate_order": PHYSICAL_GATES,
        "full_gate_order": FULL_GATES,
        "failure_gate_counts": failure_counts,
        "distance_summary": distance_stats,
        "position_trend_slope_m_per_m": slope,
        "next_single_variable_action": next_action,
        "selected_static_contact_pose": selected,
        "solutions": ranked,
    }
    write_json(output / "cp2a5_minimal_distance_static_scan.json", scan_summary)
    write_rows_csv(output / "cp2a5_minimal_distance_static_scan.csv", ranked)
    write_json(output / "selected_static_contact_pose.json", {
        "CP2A5_STATUS": status,
        "selected": selected,
        "selection_rule": "physical hard-gate pass first, then physical pass count, finger gate, residual, orientation, joint margin",
        "CP2B_STARTED": "NO",
    })
    write_json(output / "cp2a5_failure_gate_breakdown.json", {
        "CP2A5_STATUS": status,
        "total": len(rows),
        "independent_gate_pass_count": {gate: sum(bool(row[gate]) for row in rows) for gate in FULL_GATES},
        "physical_hard_gate_pass_count": sum(row["physical_hard_gate_pass"] for row in rows),
        "static_hard_gate_pass_count": sum(row["static_hard_gate_pass"] for row in rows),
        "failure_gate_counts": failure_counts,
        "distance_summary": distance_stats,
        "thresholds": cp4.STATIC_THRESHOLDS,
    })
    write_rows_csv(output / "cp2a5_ranked_candidates.csv", ranked)
    write_json(output / "cp2a5_cp2a4_statistics_correction.json", cp2a4_statistics)

    report_lines = [
        "# CP2A5 Minimal Distance Static Scan",
        "",
        f"CP2A5_STATUS={status}",
        f"STATIC_PASS_COUNT={scan_summary['STATIC_PASS_COUNT']}",
        f"BEST_D={scan_summary['BEST_D']}",
        f"BEST_CANDIDATE={scan_summary['BEST_CANDIDATE']}",
        "TRAINING_REQUIRED=NOT_ESTABLISHED",
        "DYNAMIC_STARTED=NO",
        "ISAAC_STARTED=NO",
        "PHYSICAL_BOX_STARTED=NO",
        "CP2B_STARTED=NO",
        "",
        "## Frozen Scope",
        "",
        "Only d changed. Box=1.20x0.70x0.80 m; contact_z=0.74 m; half_separation=0.15 m; orientation=TIER_A with world -z fingers; 3 CP2A3 seeds; full-wrist IK and CP2A4 FK/static gates reused.",
        f"Full-wrist solves={len(rows)} across d={list(DISTANCES_M)}; NoWrists seed preparation={len(DISTANCES_M)}; no Isaac, physical box, dynamics, contact, CP2B, or training.",
        "",
        "## CP2A4 Statistics Correction",
        "",
        f"Independent joint_limits={cp2a4_statistics['independent_joint_limits']}/270.",
        "The old zero in the original cumulative joint-limit field was a report-only error from the missing finite field in the JSON audit; the saved CSV recomputation restores the chain. IK, thresholds, and saved q were unchanged.",
        f"Corrected original cumulative={cp2a4_statistics['corrected_original_order']}",
        "",
        "## Ranked Candidates",
        "",
        "Rank priority: physical hard-gate pass, physical gate count, finger gate, full-gate count, maximum hand position residual, palm error, finger error, joint margin.",
    ]
    for row in ranked:
        report_lines.append(
            f"- rank={row['physical_gate_rank']} {row['solution_id']} d={row['d_m']:.2f} "
            f"pos={row['left_position_residual_m']:.6f}/{row['right_position_residual_m']:.6f} m "
            f"xyzL={row['left_position_error_xyz_root']} xyzR={row['right_position_error_xyz_root']} "
            f"palm={row['left_palm_normal_error_deg']:.3f}/{row['right_palm_normal_error_deg']:.3f} deg "
            f"finger={row['left_finger_direction_error_deg']:.3f}/{row['right_finger_direction_error_deg']:.3f} deg "
            f"margin={row['global_joint_limit_margin_min']:.6f} collision={not row['self_collision_pass']} "
            f"failed={row['failed_gates']}"
        )
    report_lines += [
        "",
        "## Distance Trend",
        "",
        f"Best max-hand position residual by d: {[(item['d_m'], item['best_max_hand_position_residual_m']) for item in distance_stats]}",
        f"Linear trend slope={slope} m residual per m distance.",
        f"Next single-variable recommendation: {next_action}",
        "",
        "A static pass, if present, does not authorize dynamic validation or CP2B; the selected q is recorded for explicit authorization only.",
    ]
    (output / "cp2a5_static_scan_report.md").write_text("\n".join(report_lines) + "\n")

    files = sorted(path for path in output.iterdir() if path.is_file() and path.name != "cp2a5_evidence_manifest.json")
    manifest = {
        "stage": "CP2A5_MINIMAL_DISTANCE_STATIC_SCAN",
        "CP2A5_STATUS": status,
        "TRAINING_REQUIRED": "NOT_ESTABLISHED",
        "DYNAMIC_STARTED": "NO",
        "ISAAC_STARTED": "NO",
        "PHYSICAL_BOX_STARTED": "NO",
        "CP2B_STARTED": "NO",
        "input_cp2a3": str(CP2A3_JSON),
        "input_cp2a4_run": str(CP2A4_RUN),
        "official_commit": OFFICIAL_COMMIT,
        "onnx_sha256": sha256(ONNX),
        "urdf_sha256": sha256(URDF),
        "usd_sha256": sha256(USD),
        "files": [{"path": str(path), "sha256": sha256(path)} for path in files],
    }
    write_json(output / "cp2a5_evidence_manifest.json", manifest)
    print(f"CP2A5_STATUS={status}")
    print(f"STATIC_PASS_COUNT={scan_summary['STATIC_PASS_COUNT']}")
    print(f"BEST_D={scan_summary['BEST_D']}")
    print(f"BEST_CANDIDATE={scan_summary['BEST_CANDIDATE']}")
    print("TRAINING_REQUIRED=NOT_ESTABLISHED")
    print("DYNAMIC_STARTED=NO")
    print(f"RUN_ROOT={output}")
    print(f"REPORT={output / 'cp2a5_static_scan_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
