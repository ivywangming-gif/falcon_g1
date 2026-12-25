"""Validity, physical-safety, and non-blocking quality gates for CP1.12 baselines."""
from __future__ import annotations
from typing import Mapping, Sequence

OFFICIAL_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def _direction_ok(row: Mapping) -> bool:
    desired = row["desired"]
    actual = row["steady"]["actual_body_twist"]
    means = [actual[name]["mean"] for name in ("vx", "vy", "wz")]
    return all(value == 0 or means[index] * value > 0 for index, value in enumerate(desired))


def evaluate_baseline(report: Mapping, worker_status: Mapping, expected_cases: Sequence[str]) -> dict:
    expected = list(expected_cases); rows = report.get("rows", []); names = [row.get("case") for row in rows]
    validity_failures = []
    checks = {
        "worker_return_code_zero": worker_status.get("worker_return_code") == 0,
        "worker_status_complete": worker_status.get("status") == "COMPLETE",
        "report_status_pass": report.get("status") == "PASS",
        "schema_complete": report.get("schema_version") == "CP1_12_BASELINE_V2",
        "case_matrix_complete": names == expected and report.get("case_count") == len(expected),
        "official_sha_correct": report.get("official_falcon_sha256") == OFFICIAL_SHA256,
        "official_frozen_hash": report.get("official_actor_hash_before") == report.get("official_actor_hash_after") and bool(report.get("official_actor_hash_before")),
        "deterministic_zero_sample": report.get("deterministic") is True and report.get("stochastic_sample_count") == 0,
        "zero_adapter": report.get("adapter_initialization") == "EXACT_ZERO_FINAL_LAYER",
        "command_harness_exact": report.get("command_harness_max_abs_error") == 0,
        "history_reset_hidden_contract": all(report.get(key) == "PASS" for key in ("history_contract", "adapter_hidden_advance_contract", "partial_reset_contract")),
        "all_metrics_finite": bool(rows) and all(row.get("full", {}).get("all_finite") and row.get("steady", {}).get("all_finite") for row in rows),
    }
    validity_failures.extend(name for name, passed in checks.items() if not passed)

    safety_failures = []
    by_name = {row.get("case"): row for row in rows}
    stand = by_name.get("stand")
    if stand is None:
        safety_failures.append("stand_missing")
    else:
        full = stand["full"]
        if full["termination_count"] != 0: safety_failures.append("stand_termination")
        if not full["all_finite"]: safety_failures.append("stand_nonfinite")
        if full["root_height_min"] < 0.55: safety_failures.append("stand_root_height_hard_event")

    low_speed = [row for row in rows if row.get("case") != "stand" and max(abs(value) for value in row.get("desired", (999,))) <= 0.2]
    repeated_termination = [row["case"] for row in low_speed if row["full"]["unique_failed_envs"] > 0]
    torque_bad = [row["case"] for row in low_speed if row["full"]["torque_saturation_fraction"] > 0.005]
    illegal_bad = [row["case"] for row in low_speed if row["full"]["illegal_contact_fraction"] > 0.005]
    root_bad = [row["case"] for row in low_speed if row["full"]["root_height_min"] < 0.55]
    if len(repeated_termination) >= 2: safety_failures.append("systemic_low_speed_termination")
    if len(torque_bad) >= 2: safety_failures.append("systemic_low_speed_torque_saturation")
    if len(illegal_bad) >= 2: safety_failures.append("systemic_low_speed_illegal_contact")
    if len(root_bad) >= 2: safety_failures.append("systemic_low_speed_root_height")

    nonzero = [row for row in rows if row.get("case") != "stand"]
    direction_count = sum(_direction_ok(row) for row in nonzero)
    quality = {
        "direction_correct_count": direction_count,
        "nonzero_case_count": len(nonzero),
        "direction_correct_fraction": direction_count / max(len(nonzero), 1),
        "median_command_error": None if not nonzero else sorted(row["steady"]["command_error"] for row in nonzero)[len(nonzero) // 2],
    }
    quality_pass = bool(nonzero) and quality["direction_correct_fraction"] >= 0.90
    validity_pass = not validity_failures
    safety_pass = validity_pass and not safety_failures
    return {
        "status": "PASS" if validity_pass and safety_pass else "FAIL",
        "BASELINE_VALIDITY_PASS": "YES" if validity_pass else "NO",
        "BASELINE_SAFETY_PASS": "YES" if safety_pass else "NO",
        "BASELINE_QUALITY_PASS": "YES" if quality_pass else "NO",
        "TRAINING_RESTART_ELIGIBLE": "YES" if validity_pass and safety_pass else "NO",
        "validity_checks": checks,
        "validity_failures": validity_failures,
        "safety_failures": safety_failures,
        "low_speed_safety_evidence": {"termination_cases": repeated_termination, "torque_saturation_cases": torque_bad, "illegal_contact_cases": illegal_bad, "root_height_cases": root_bad},
        "quality_report_only": quality,
        "quality_is_blocking": False,
    }
