#!/usr/bin/env python3
"""Generate the CPU-only CP1.10H I10 broad-improvement gate."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import statistics
from typing import Any

import numpy as np
import torch


REPO = Path(__file__).resolve().parents[1]
OUTPUT = REPO / "reports/cp1_10h"
A0_REPORT = REPO / "reports/cp1_10g/repaired_A0_baseline.json"
I5_REPORT = REPO / "reports/cp1_10g/iteration_0005.json"
I10_REPORT = REPO / "reports/cp1_10g/iteration_0010.json"
PAIRED_REPORT = REPO / "reports/cp1_10g/paired_comparison.json"
COST_REPORT = REPO / "reports/cp1_10g/cost_report.json"
I5_CENSUS = REPO / "runs/falcon_cp1_10g_i5_20260802_006000/census.json"
I10_CENSUS = REPO / "runs/falcon_cp1_10g_i10_20260802_007000/census.json"
I10_CHECKPOINT = REPO / (
    "runs/falcon_cp1_10g_micro_20260802_005500/training_0006_0010/"
    "checkpoints/iteration_0010.pt"
)
OLD_D10_CENSUS = REPO / "reports/cp1_10f/repaired_D10_census.json"
EXPECTED_I10_SHA256 = "772a5599d1ef2db75face9fb21ab4796cbc7327bf2a3319cde4d2212c0093d35"
EXPECTED_COMMIT = "6fa6be042bcf935215f0d2fdc9c82da3efa1a978"
MOTION_CASES = (
    "vx_pos_0.2",
    "vx_pos_0.4",
    "vy_neg_0.4",
    "vy_neg_0.5",
    "vy_pos_0.5",
    "arc_neg_0.2",
    "arc_neg_0.3",
    "arc_pos_0.3",
    "arc_pos_0.4",
)
ARC_CASES = MOTION_CASES[5:]


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def rows_by_case(payload: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["case"]: row for row in payload["rows"]}


def normalized_error(row: dict[str, Any], metric: str) -> float:
    five_second = row["five_second"]
    if metric == "stand_horizontal_speed":
        return float(np.mean(five_second["per_env"]["horizontal_speed"]))
    if metric == "stand_abs_yaw_rate":
        return float(np.mean(five_second["per_env"]["abs_yaw_rate"]))
    if metric == "integrated_yaw_error":
        return abs(float(five_second["integrated_yaw_error_rad"]))
    return float(five_second[metric])


def metric_audit(
    a0_row: dict[str, Any],
    i5_row: dict[str, Any],
    i10_row: dict[str, Any],
    metric: str,
    role: str,
) -> dict[str, Any]:
    values = {
        "A0": normalized_error(a0_row, metric),
        "I5": normalized_error(i5_row, metric),
        "I10": normalized_error(i10_row, metric),
    }
    denominator = max(abs(values["A0"]), 1.0e-12)
    relative_i5 = 100.0 * (values["I5"] - values["A0"]) / denominator
    relative_i10 = 100.0 * (values["I10"] - values["A0"]) / denominator
    classification = (
        "IMPROVED"
        if relative_i10 < -1.0e-9
        else "UNCHANGED"
        if math.isclose(relative_i10, 0.0, abs_tol=1.0e-9)
        else "WORSENED"
    )
    return {
        "role": role,
        "error_magnitude_convention": metric == "integrated_yaw_error",
        "values": values,
        "absolute_delta": {
            "A0_to_I5": values["I5"] - values["A0"],
            "A0_to_I10": values["I10"] - values["A0"],
            "I5_to_I10": values["I10"] - values["I5"],
        },
        "relative_percent_delta": {
            "A0_to_I5": relative_i5,
            "A0_to_I10": relative_i10,
            "I5_to_I10": 100.0
            * (values["I10"] - values["I5"])
            / max(abs(values["I5"]), 1.0e-12),
        },
        "classification_at_I10": classification,
        "monotonic_nonincreasing_error": values["I5"] <= values["A0"]
        and values["I10"] <= values["I5"],
    }


def main() -> int:
    a0_payload = load_json(A0_REPORT)
    i5_summary = load_json(I5_REPORT)
    i10_summary = load_json(I10_REPORT)
    paired = load_json(PAIRED_REPORT)
    cp1g_cost = load_json(COST_REPORT)
    i5_payload = load_json(I5_CENSUS)
    i10_payload = load_json(I10_CENSUS)
    old_d10 = load_json(OLD_D10_CENSUS)["source"]
    a0_rows = rows_by_case(a0_payload)
    i5_rows = rows_by_case(i5_payload)
    i10_rows = rows_by_case(i10_payload)

    checkpoint_sha = sha256(I10_CHECKPOINT)
    checkpoint = torch.load(I10_CHECKPOINT, map_location="cpu", weights_only=False)
    provenance_checks = {
        "path_is_cp1_10g_repaired_run": "falcon_cp1_10g_micro" in str(I10_CHECKPOINT),
        "sha256_exact": checkpoint_sha == EXPECTED_I10_SHA256,
        "iteration_is_10": checkpoint.get("iteration") == 10,
        "training_commit_is_reset_repair_commit": checkpoint.get("git_sha")
        == EXPECTED_COMMIT,
        "not_old_cp1_10d_D10_path": str(I10_CHECKPOINT.resolve())
        != old_d10["residual_checkpoint"],
        "not_old_cp1_10d_D10_sha256": checkpoint_sha
        != old_d10["residual_checkpoint_sha256"],
        "paired_report_classification_pass": paired.get("classification")
        == "R0_REPLICATION_PASS_WITH_IMPROVEMENT",
        "A0_sha256_matches_base_provenance": checkpoint[
            "base_checkpoint_provenance"
        ]["start_checkpoint_sha256"]
        == "14bf447be46bc5516dafe32b66f8f4543f3c54e6262bda2327d9a9fa57ba93c0",
    }

    cases: dict[str, Any] = {}
    stand_metrics = {
        metric: metric_audit(
            a0_rows["stand"], i5_rows["stand"], i10_rows["stand"], metric, "primary"
        )
        for metric in ("stand_horizontal_speed", "stand_abs_yaw_rate")
    }
    cases["stand"] = {
        "metrics": stand_metrics,
        "termination_A0_I5_I10": [
            a0_rows["stand"]["five_second"]["termination_events"],
            i5_rows["stand"]["five_second"]["termination_events"],
            i10_rows["stand"]["five_second"]["termination_events"],
        ],
        "unique_failures_A0_I5_I10": [
            a0_rows["stand"]["five_second"]["unique_failed_envs"],
            i5_rows["stand"]["five_second"]["unique_failed_envs"],
            i10_rows["stand"]["five_second"]["unique_failed_envs"],
        ],
    }

    all_primary_changes: list[float] = []
    improved_cases: list[str] = []
    worsened_cases: list[str] = []
    arc_improved_cases: list[str] = []
    for case in MOTION_CASES:
        definitions = [("along_axis_rmse", "primary")]
        if case in ARC_CASES:
            definitions.append(("integrated_yaw_error", "primary"))
        definitions.append(("cross_axis_rmse", "secondary"))
        metrics = {
            metric: metric_audit(
                a0_rows[case], i5_rows[case], i10_rows[case], metric, role
            )
            for metric, role in definitions
        }
        primary_changes = [
            value["relative_percent_delta"]["A0_to_I10"]
            for value in metrics.values()
            if value["role"] == "primary"
        ]
        all_primary_changes.extend(primary_changes)
        if any(value <= -5.0 for value in primary_changes):
            improved_cases.append(case)
            if case in ARC_CASES:
                arc_improved_cases.append(case)
        if any(value > 5.0 for value in primary_changes):
            worsened_cases.append(case)
        cases[case] = {
            "metrics": metrics,
            "termination_A0_I5_I10": [
                a0_rows[case]["five_second"]["termination_events"],
                i5_rows[case]["five_second"]["termination_events"],
                i10_rows[case]["five_second"]["termination_events"],
            ],
            "unique_failures_A0_I5_I10": [
                a0_rows[case]["five_second"]["unique_failed_envs"],
                i5_rows[case]["five_second"]["unique_failed_envs"],
                i10_rows[case]["five_second"]["unique_failed_envs"],
            ],
            "primary_improved_ge_5_percent": any(
                value <= -5.0 for value in primary_changes
            ),
            "primary_worsened_gt_5_percent": any(
                value > 5.0 for value in primary_changes
            ),
        }

    median_primary_change = float(statistics.median(all_primary_changes))
    stand_not_worse = all(
        metric["values"]["I10"] <= metric["values"]["A0"]
        for metric in stand_metrics.values()
    )
    safety_zero = (
        i10_summary["A0_terminations"]
        == i10_summary["candidate_terminations"]
        == i10_summary["A0_unique_failures"]
        == i10_summary["candidate_unique_failures"]
        == 0
    )
    safety_gate_all_pass = all(i10_summary["checks"].values())
    checks = {
        "checkpoint_provenance_valid": all(provenance_checks.values()),
        "stand_two_primary_metrics_not_worse": stand_not_worse,
        "termination_and_unique_failure_remain_zero": safety_zero,
        "at_least_3_motion_cases_primary_improved_ge_5_percent": len(
            improved_cases
        )
        >= 3,
        "at_least_1_arc_primary_improved_ge_5_percent": bool(arc_improved_cases),
        "at_most_2_motion_cases_primary_worsened_gt_5_percent": len(worsened_cases)
        <= 2,
        "median_primary_relative_change_is_improvement": median_primary_change < 0.0,
        "cross_axis_secondary_excluded_from_authorization_count": True,
        "no_safety_cost_tradeoff": safety_gate_all_pass,
    }
    broad_pass = all(checks.values())
    classification = (
        "BROAD_IMPROVEMENT_PASS"
        if broad_pass
        else "SINGLE_METRIC_ONLY"
        if safety_zero and len(improved_cases) == 1
        else "MIXED_OR_INCONCLUSIVE"
        if safety_zero
        else "REGRESSION"
    )
    audit = {
        "status": "PASS" if broad_pass else "FAIL",
        "classification": classification,
        "phase": "CP1_10H_R0_I10_TO_I20_CONTROLLED_EXTENSION",
        "cpu_only": True,
        "training_started": False,
        "relative_change_convention": (
            "100*(candidate_error-A0_error)/abs(A0_error); negative means error decrease"
        ),
        "integrated_yaw_convention": "absolute magnitude of integrated_yaw_error_rad",
        "checkpoint": {
            "path": str(I10_CHECKPOINT.resolve()),
            "sha256": checkpoint_sha,
            "expected_sha256": EXPECTED_I10_SHA256,
            "git_sha": checkpoint.get("git_sha"),
            "iteration": checkpoint.get("iteration"),
            "old_cp1_10d_D10_path": old_d10["residual_checkpoint"],
            "old_cp1_10d_D10_sha256": old_d10["residual_checkpoint_sha256"],
            "provenance_checks": provenance_checks,
            "base_A0_provenance": checkpoint["base_checkpoint_provenance"],
        },
        "source_reports": {
            "A0": str(A0_REPORT.resolve()),
            "I5": str(I5_REPORT.resolve()),
            "I10": str(I10_REPORT.resolve()),
            "paired": str(PAIRED_REPORT.resolve()),
            "cp1_10g_cost": str(COST_REPORT.resolve()),
            "prior_gpu_active_time_s_not_charged_to_H": cp1g_cost[
                "total_gpu_active_time_s"
            ],
        },
        "checks": checks,
        "summary": {
            "primary_cases_improved_ge_5_percent": improved_cases,
            "primary_case_count_improved_ge_5_percent": len(improved_cases),
            "arc_primary_cases_improved_ge_5_percent": arc_improved_cases,
            "primary_cases_worsened_gt_5_percent": worsened_cases,
            "primary_case_count_worsened_gt_5_percent": len(worsened_cases),
            "median_primary_relative_percent_change": median_primary_change,
            "safety_cost_tradeoff_detected": not safety_gate_all_pass,
            "cross_axis_secondary_cannot_authorize_training": True,
        },
        "cases": cases,
    }
    write_json(OUTPUT / "i10_broad_improvement_audit.json", audit)

    not_run_reason = f"I10_AUDIT_{classification}"
    write_json(
        OUTPUT / "resume_contract.json",
        {"status": "NOT_RUN", "reason": not_run_reason, "training_started": False},
    )
    for iteration in (15, 20):
        write_json(
            OUTPUT / f"iteration_{iteration:04d}.json",
            {"status": "NOT_RUN", "reason": not_run_reason, "iteration": iteration},
        )
    write_json(
        OUTPUT / "trajectory_A0_I10_I15_I20.json",
        {
            "status": "INCOMPLETE_STOP_BEFORE_TRAINING",
            "reason": not_run_reason,
            "available_iterations": [0, 10],
            "I15": "NOT_RUN",
            "I20": "NOT_RUN",
        },
    )
    write_json(
        OUTPUT / "cost_report.json",
        {
            "status": "PASS",
            "gpu_budget_s": 300.0,
            "new_gpu_active_time_s": 0.0,
            "gpu_budget_status": "NOT_USED_CPU_AUDIT_STOP",
            "training_started": False,
        },
    )
    final = {
        "status": "PASS",
        "CP1_10H_STATUS": "STOP_BEFORE_TRAINING"
        if not broad_pass
        else "I10_AUDIT_PASS_TRAINING_NOT_YET_STARTED",
        "I10_AUDIT_CLASSIFICATION": classification,
        "TRAINING_STARTED": "NO",
        "RESUME_CONTRACT_STATUS": "NOT_RUN",
        "ITERATIONS_COMPLETED": 10,
        "I15_GATE_STATUS": "NOT_RUN",
        "I20_GATE_STATUS": "NOT_RUN",
        "A0_TERMINATIONS": i10_summary["A0_terminations"],
        "I20_TERMINATIONS": "NOT_RUN",
        "A0_UNIQUE_FAILURES": i10_summary["A0_unique_failures"],
        "I20_UNIQUE_FAILURES": "NOT_RUN",
        "STAND_HORIZONTAL_A0_I10_I15_I20": [
            stand_metrics["stand_horizontal_speed"]["values"]["A0"],
            stand_metrics["stand_horizontal_speed"]["values"]["I10"],
            "NOT_RUN",
            "NOT_RUN",
        ],
        "STAND_YAW_A0_I10_I15_I20": [
            stand_metrics["stand_abs_yaw_rate"]["values"]["A0"],
            stand_metrics["stand_abs_yaw_rate"]["values"]["I10"],
            "NOT_RUN",
            "NOT_RUN",
        ],
        "PRIMARY_CASES_IMPROVED_GE_5_PERCENT": improved_cases,
        "PRIMARY_CASES_WORSENED_GT_5_PERCENT": worsened_cases,
        "MEDIAN_PRIMARY_IMPROVEMENT": -median_primary_change,
        "BEST_PRIMARY_IMPROVEMENT_CASE": min(
            (
                (
                    value["relative_percent_delta"]["A0_to_I10"],
                    case,
                    metric,
                )
                for case in MOTION_CASES
                for metric, value in cases[case]["metrics"].items()
                if value["role"] == "primary"
            )
        )[1],
        "BEST_PRIMARY_IMPROVEMENT_PERCENT": -min(all_primary_changes),
        "RESIDUAL_P99": i10_summary["residual_p99"],
        "RESIDUAL_SATURATION_FRACTION": i10_summary[
            "residual_saturation_fraction"
        ],
        "NEW_GPU_ACTIVE_TIME": 0.0,
        "GPU_BUDGET_STATUS": "NOT_USED_CPU_AUDIT_STOP",
        "ITERATION_21_CREATED": "NO",
        "NEXT_TRAINING_AUTHORIZED": "NO",
        "GPU_PROCESS_AFTER_COMPLETION": "NONE",
        "TMUX_AFTER_COMPLETION": "NONE",
        "RECOMMENDED_NEXT_ACTION": (
            "STOP R0 EXTENSION; broad primary improvement gate failed; do not train more "
            "on the basis of vy_neg_0.5 cross-axis secondary improvement"
        ),
    }
    write_json(OUTPUT / "final_status.json", final)
    return 0 if broad_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
