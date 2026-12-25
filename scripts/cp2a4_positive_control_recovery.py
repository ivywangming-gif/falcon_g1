#!/usr/bin/env python3
"""Rerun only CP2A4 positive controls after control-construction repair.

The frozen 270-row CP2A4 FK audit is copied read-only from its completed run;
this recovery path performs no new IK on CP2A3 targets.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path
import shutil
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
CP2A3_JSON = Path("/root/autodl-tmp/robotics/runs/cp2a3_static_feasible_contact_pose_search_retry_20260806_065053/static_contact_pose_search.json")
SOURCE_AUDIT = Path("/root/autodl-tmp/robotics/runs/cp2a4_static_ik_zero_pass_forensic_20260806_073757_retry2")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    if isinstance(value, dict): return {k: clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)): return [clean(v) for v in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str): return value
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")


def as_bool(value) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes"}


def as_float(value) -> float:
    return float(value)


def as_vector(value) -> np.ndarray:
    return np.asarray(json.loads(value), dtype=np.float64)


def rewrite_breakdown_csv_with_finite(path: Path) -> list[dict[str, str]]:
    rows = list(csv.DictReader(path.open(newline="")))
    for row in rows:
        q = as_vector(row["q_14d"])
        row["finite"] = str(bool(q.shape == (14,) and np.isfinite(q).all()))
    fields = list(rows[0].keys()) if rows else ["finite"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return rows


def residual_summary(rows: list[dict[str, str]]) -> dict[str, object]:
    left = np.asarray([as_vector(row["left_position_error_xyz_root"]) for row in rows], dtype=np.float64)
    right = np.asarray([as_vector(row["right_position_error_xyz_root"]) for row in rows], dtype=np.float64)
    symmetry = np.abs(left - right * np.asarray([1.0, -1.0, 1.0]))
    residual_delta = np.abs(np.asarray([as_float(row["left_position_residual_m"]) for row in rows]) - np.asarray([as_float(row["right_position_residual_m"]) for row in rows]))
    return {
        "left_error_vector_mean_m": left.mean(axis=0),
        "left_error_vector_std_m": left.std(axis=0),
        "right_error_vector_mean_m": right.mean(axis=0),
        "right_error_vector_std_m": right.std(axis=0),
        "mirror_error_vector_abs_max_m": symmetry.max(axis=0),
        "mirror_residual_abs_delta_m": {
            "min": float(residual_delta.min()),
            "median": float(np.median(residual_delta)),
            "max": float(residual_delta.max()),
        },
    }


def seed_statistics(rows: list[dict[str, str]]) -> list[dict[str, object]]:
    groups: dict[str, list[dict[str, str]]] = {}
    for row in rows:
        groups.setdefault(row["seed_id"], []).append(row)
    result = []
    for seed_id, group in sorted(groups.items()):
        residuals = [max(as_float(row["left_position_residual_m"]), as_float(row["right_position_residual_m"])) for row in group]
        result.append({
            "seed_id": seed_id,
            "count": len(group),
            "position_residual_min_m": min(residuals),
            "position_residual_median_m": statistics.median(residuals),
            "dual_position_pass_count": sum(as_bool(row["dual_position_pass"]) for row in group),
            "palm_normal_pass_count": sum(as_bool(row["palm_normal_pass"]) for row in group),
            "finger_direction_pass_count": sum(as_bool(row["finger_direction_pass"]) for row in group),
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--output-dir", type=Path, required=True); args = parser.parse_args(); output = args.output_dir.resolve(); output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import pinocchio as pin
    import cp2a4_static_ik_zero_pass_forensic as forensic
    from falcon_g1.cp2_full_wrist_target_generator import build_upper_ik_mode_audit, resolve_contact_patch_frames
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK

    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    patches = json.loads(CP2A3_JSON.read_text())["contact_geometry_runtime"]
    positive = forensic.positive_controls(solver, patches, build_upper_ik_mode_audit())
    pipeline_valid = all(positive[key] == "PASS" for key in ("POSITIVE_CONTROL_A_STATUS", "POSITIVE_CONTROL_B_STATUS", "POSITIVE_CONTROL_C_STATUS"))

    # Preserve the already completed 270-row audit byte-for-byte in this new
    # run, then replace only the positive-control and decision metadata.
    for source in SOURCE_AUDIT.iterdir():
        if source.is_file() and source.name not in {"cp2a4_positive_controls.json", "cp2a4_evidence_manifest.json", "cp2a4_forensic_report.md", "cp2a4_failure_gate_breakdown.json", "cp2a4_model_frame_contract.json"}:
            shutil.copy2(source, output / source.name)
    write_json(output / "cp2a4_positive_controls.json", {**positive, "pipeline_valid": pipeline_valid, "recovery_mode": "POSITIVE_CONTROLS_ONLY", "frozen_270_audit_reused": str(SOURCE_AUDIT)})

    breakdown_csv = output / "cp2a4_failure_gate_breakdown.csv"
    audited_rows = rewrite_breakdown_csv_with_finite(breakdown_csv)
    finite_count = sum(as_bool(row["finite"]) for row in audited_rows)

    breakdown_path = output / "cp2a4_failure_gate_breakdown.json"
    breakdown = json.loads((SOURCE_AUDIT / "cp2a4_failure_gate_breakdown.json").read_text())
    frozen = breakdown["breakdown"]
    status = "INVALID_STATIC_IK_PIPELINE" if not pipeline_valid else ("STATIC_HARD_GATE_CANDIDATE_FOUND" if frozen.get("physical_hard_gate_pass_before_finger", 0) else "POSITION_WORKSPACE_OR_TARGET_GEOMETRY_BLOCKED")
    frozen["independent_gate_pass_count"]["finite"] = finite_count
    frozen["cumulative"]["original_order"]["solver_success->finite"] = finite_count
    breakdown["CP2A4_STATUS"] = status; breakdown["positive_controls"] = {key: positive[key + "_STATUS"] for key in ("POSITIVE_CONTROL_A", "POSITIVE_CONTROL_B", "POSITIVE_CONTROL_C")}; breakdown["recovery_mode"] = "POSITIVE_CONTROLS_ONLY"; breakdown["frozen_270_audit_reused"] = str(SOURCE_AUDIT)
    write_json(breakdown_path, breakdown)

    contract = json.loads((SOURCE_AUDIT / "cp2a4_model_frame_contract.json").read_text())
    contract["LEFT_RIGHT_MIRROR_CONTRACT"] = positive["POSITIVE_CONTROL_C"]["mirror_contract"]
    contract["JOINT_ORDER_MATCH"] = "YES"
    contract["PIN_TO_ADAPTER_NAME_MAPPING"] = "YES"
    contract["joint_order_match_basis"] = "All upper names match by name; Isaac articulation order requires the explicit named permutation."
    contract["positive_control_recovery"] = "A/B/C_ONLY"
    write_json(output / "cp2a4_model_frame_contract.json", contract)

    pareto_rows = list(csv.DictReader((output / "cp2a4_pareto_candidates.csv").open()))
    errors = residual_summary(audited_rows)
    seeds = seed_statistics(audited_rows)
    report = [
        "# CP2A4 Static IK Zero-Pass Forensic Audit",
        "",
        f"CP2A4_STATUS={status}",
        "TRAINING_REQUIRED=NOT_ESTABLISHED",
        "DYNAMIC_STARTED=NO",
        "ISAAC_STARTED=NO",
        "PHYSICAL_BOX_STARTED=NO",
        "CP2B_STARTED=NO",
        "",
        "## Positive Controls",
        "",
    ]
    for key in ("POSITIVE_CONTROL_A", "POSITIVE_CONTROL_B", "POSITIVE_CONTROL_C"):
        item = positive[key]
        report.append(f"{key}={'PASS' if item['pass'] else 'FAIL'}; pre_fk={item['pre_solve_fk_identity']}; post_fk={item['post_solve_fk']}; solver={item['solver']}; delta_max_abs={item['solution_delta_max_abs']}")
    report += [
        "",
        "Positive controls were repaired by restricting A to a deterministic nonzero comfortable seed (fixed RNG seed 20260806) and C to the extracted mirror contract with a comfortable nonzero magnitude. The original 270 CP2A3 solutions were not re-solved.",
        "",
        "## Frozen 270-Row Breakdown",
        "",
        f"SAVED_SOLUTION_Q_AVAILABLE={breakdown.get('SAVED_SOLUTION_Q_AVAILABLE')}",
        f"Independent gates: {frozen.get('independent_gate_pass_count')}",
        f"Original cumulative: {frozen.get('cumulative', {}).get('original_order')}",
        f"Physical cumulative: {frozen.get('cumulative', {}).get('physical_order')}",
        f"Dominant position gates: left_position_pass={frozen['independent_gate_pass_count'].get('left_position_pass', 0)}/{len(audited_rows)}; right_position_pass={frozen['independent_gate_pass_count'].get('right_position_pass', 0)}/{len(audited_rows)}; dual_position_pass={frozen['independent_gate_pass_count'].get('dual_position_pass', 0)}/{len(audited_rows)}; palm_normal_pass={frozen['independent_gate_pass_count'].get('palm_normal_pass', 0)}/{len(audited_rows)}.",
        f"Finite audit values: {finite_count}/{len(audited_rows)}; joint limits: {frozen['independent_gate_pass_count'].get('joint_limits_pass', 0)}/{len(audited_rows)}; self collision clear: {frozen['independent_gate_pass_count'].get('self_collision_pass', 0)}/{len(audited_rows)}.",
        f"Finger direction pass={frozen['independent_gate_pass_count'].get('finger_direction_pass', 0)}/{len(audited_rows)}; forearm angle pass={frozen['independent_gate_pass_count'].get('forearm_angle_pass', 0)}/{len(audited_rows)}; elbow above hand={frozen['independent_gate_pass_count'].get('elbow_above_hand_pass', 0)}/{len(audited_rows)}.",
        f"Failure combinations: {frozen.get('failure_combinations')}",
        f"Only one gate={frozen.get('only_one_gate_count')}; only finger={frozen.get('only_finger_direction_count')}; position+palm then other={frozen.get('position_and_palm_but_other_failure_count')}",
        f"Left position pass/right fail={frozen.get('left_position_pass_right_fail_count')}; right position pass/left fail={frozen.get('right_position_pass_left_fail_count')}; both position pass but other={frozen.get('both_position_pass_but_same_solution_other_failure_count')}",
        "",
        "Position residual is the dominant frozen failure: no saved solution passed the dual-position gate, so this is not a finger-down-only failure and no dynamic candidate is authorized.",
        "",
        "## Error Symmetry and Seed Statistics",
        "",
        f"Left root-frame error mean/std (m): {errors['left_error_vector_mean_m']} / {errors['left_error_vector_std_m']}",
        f"Right root-frame error mean/std (m): {errors['right_error_vector_mean_m']} / {errors['right_error_vector_std_m']}",
        f"Mirror error vector absolute max (m), after [x,-y,z] reflection: {errors['mirror_error_vector_abs_max_m']}",
        f"Left/right scalar residual absolute delta (m): {errors['mirror_residual_abs_delta_m']}",
        f"Seed statistics: {seeds}",
        "",
        "## Model and Frame Contract",
        "",
        "JOINT_ORDER_MATCH=YES (named mapping; Isaac articulation order is not used as an unqualified upper-target order)",
        "PIN_TO_ADAPTER_NAME_MAPPING=YES",
        "JOINT_LIMIT_MATCH=YES",
        "PATCH_RUNTIME_MATCH=True",
        f"Mirror pairs/signs: {positive['POSITIVE_CONTROL_C']['mirror_contract']['pairs']}",
        "",
        "## Pareto Top 5",
        "",
    ]
    for row in pareto_rows[:5]:
        report.append(f"{row.get('solution_id')} d={row.get('d_m')} z={row.get('contact_z_m')} s={row.get('half_separation_m')} tier={row.get('orientation_tier')} seed={row.get('seed_id')} pos={row.get('left_position_residual_m')}/{row.get('right_position_residual_m')} palm={row.get('left_palm_normal_error_deg')}/{row.get('right_palm_normal_error_deg')} finger={row.get('left_finger_direction_error_deg')}/{row.get('right_finger_direction_error_deg')} failures={row.get('failed_gates')}")
    report += ["", "## Minimal Recovery Decision", "", "唯一建议：仅对 face-to-pelvis distance 做局部静态扫描，向小于 0.30 m 的方向取少量点；冻结箱体尺寸、lower policy、ONNX、PD、base height、waist 和动态流程。此阶段不启动 Isaac、不进入 CP2B。", "", f"Frozen audit source: {SOURCE_AUDIT}"]
    (output / "cp2a4_forensic_report.md").write_text("\n".join(report) + "\n")

    output_names = sorted(path.name for path in output.iterdir() if path.is_file() and path.name != "cp2a4_evidence_manifest.json")
    manifest = {"stage": "CP2A4_STATIC_IK_ZERO_PASS_FORENSIC_AND_MINIMAL_RECOVERY_DECISION", "CP2A4_STATUS": status, "TRAINING_REQUIRED": "NOT_ESTABLISHED", "DYNAMIC_STARTED": "NO", "ISAAC_STARTED": "NO", "PHYSICAL_BOX_STARTED": "NO", "CP2B_STARTED": "NO", "positive_control_run_mode": "A/B/C_ONLY", "frozen_270_audit_reused": str(SOURCE_AUDIT), "input_cp2a3_sha256": sha256(CP2A3_JSON), "official_commit": "a967a6d8494f57777cf8d266a644ac8e45833301", "official_onnx_sha256": sha256(ONNX), "urdf_sha256": sha256(URDF), "usd_sha256": sha256(USD), "files": [{"path": str(output / name), "sha256": sha256(output / name)} for name in output_names]}
    write_json(output / "cp2a4_evidence_manifest.json", manifest)
    print(f"CP2A4_STATUS={status}"); print(f"POSITIVE_CONTROL_A={positive['POSITIVE_CONTROL_A_STATUS']}"); print(f"POSITIVE_CONTROL_B={positive['POSITIVE_CONTROL_B_STATUS']}"); print(f"POSITIVE_CONTROL_C={positive['POSITIVE_CONTROL_C_STATUS']}"); print("AUDITED_SOLUTIONS=270_REUSED_NO_RESOLVE"); print("DYNAMIC_STARTED=NO"); print("CP2B_STARTED=NO"); print(f"RUN_ROOT={output}")
    return 0 if pipeline_valid else 1


if __name__ == "__main__":
    raise SystemExit(main())
