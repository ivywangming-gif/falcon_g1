#!/usr/bin/env python3
"""Generate the no-training CP1.10E paired review reports."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from falcon_g1.cp1_10e_audit import (
    HEIGHT_TERMINATION_THRESHOLD,
    R0_STAND_THRESHOLD,
    STAND_ABSOLUTE_QUALIFICATION,
    paired_delta,
    per_env_metrics,
    repeat_statistics,
    root_height_equivalence,
    stand_equivalence_margin,
)


REPO = Path(__file__).resolve().parents[1]
REPORT_ROOT = REPO / "reports/cp1_10e"
ANCHOR_CASES = (
    "vx_pos_0.2",
    "vx_pos_0.4",
    "vy_neg_0.4",
    "vy_pos_0.5",
    "vy_neg_0.5",
    "arc_neg_0.2",
    "arc_pos_0.3",
    "arc_neg_0.3",
    "arc_pos_0.4",
)
REPEAT_METRICS = (
    "termination_event_count",
    "unique_env_failure_count",
    "time_to_first_termination",
    "root_height_min",
    "root_height_p01",
    "root_height_p05",
    "horizontal_speed",
    "abs_yaw_rate",
    "along_axis_rmse",
    "cross_axis_rmse",
    "integrated_yaw_error",
    "torque_saturation_fraction",
    "action_clip_fraction",
)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def rows_by_case(census: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {row["case"]: row for row in census["rows"]}


def telemetry(row: dict[str, Any]) -> dict[str, np.ndarray]:
    with np.load(row["five_second"]["telemetry_path"]) as data:
        return {name: np.array(data[name]) for name in data.files}


def audit_trace(census: dict[str, Any], case: str) -> dict[str, np.ndarray]:
    with np.load(census["audit_paths"][case]) as data:
        return {name: np.array(data[name]) for name in data.files}


def scalar_metrics(row: dict[str, Any]) -> dict[str, float | int | None]:
    item = row["five_second"]
    data = telemetry(row)
    body = np.asarray(data["body_velocity"], dtype=np.float64)
    command = np.asarray(row["command"], dtype=np.float64)
    linear_magnitude = float(np.linalg.norm(command[:2]))
    if linear_magnitude > 0.0:
        direction = command[:2] / linear_magnitude
        cross_direction = np.array([-direction[1], direction[0]])
        cross = np.sum(body[..., :2] * cross_direction, axis=-1)
        cross_rmse = float(np.sqrt(np.mean(np.square(cross))))
    else:
        cross_rmse = float(np.sqrt(np.mean(np.square(body[..., :2]))))
    root_height = np.asarray(data["root_height"], dtype=np.float64)
    mean_vx = float(body[..., 0].mean())
    mean_vy = float(body[..., 1].mean())
    integrated_yaw_error = float(
        np.mean(
            np.abs(
                np.sum(body[..., 2], axis=0) * 0.005
                - command[2] * body.shape[0] * 0.005
            )
        )
    )
    return {
        "termination_event_count": int(item["termination_event_count"]),
        "unique_env_failure_count": int(item["unique_env_failure_count"]),
        "time_to_first_termination": item["time_to_first_termination"],
        "root_height_min": float(root_height.min()),
        "root_height_p01": float(np.quantile(root_height, 0.01)),
        "root_height_p05": float(np.quantile(root_height, 0.05)),
        "horizontal_speed": float(np.hypot(mean_vx, mean_vy)),
        "abs_yaw_rate": abs(float(body[..., 2].mean())),
        "along_axis_rmse": float(item["along_axis_rmse"]),
        "cross_axis_rmse": cross_rmse,
        "integrated_yaw_error": integrated_yaw_error,
        "torque_saturation_fraction": float(item["torque_saturation_fraction"]),
        "action_clip_fraction": float(item["action_clip_fraction"]),
    }


def scalar_delta(candidate: dict[str, Any], baseline: dict[str, Any]) -> dict[str, Any]:
    result = {}
    for name in REPEAT_METRICS:
        left = candidate[name]
        right = baseline[name]
        result[name] = None if left is None or right is None else float(left) - float(right)
    return result


def telemetry_max_abs_delta(left: dict[str, np.ndarray], right: dict[str, np.ndarray]) -> float:
    values = []
    for name in left:
        if name not in right or left[name].shape != right[name].shape:
            return float("inf")
        if np.issubdtype(left[name].dtype, np.number):
            values.append(float(np.max(np.abs(left[name].astype(float) - right[name].astype(float)))))
        else:
            values.append(0.0 if np.array_equal(left[name], right[name]) else 1.0)
    return max(values, default=0.0)


def repeatability_report(repeats: list[dict[str, Any]]) -> dict[str, Any]:
    rows = [rows_by_case(census) for census in repeats]
    case_order = [row["case"] for row in repeats[0]["rows"]]
    per_case = {}
    max_noise = {name: 0.0 for name in REPEAT_METRICS}
    maximum_raw_telemetry_delta = 0.0
    all_arrays_equal = True
    for case in case_order:
        metrics = [scalar_metrics(repeat_rows[case]) for repeat_rows in rows]
        case_result = {}
        for name in REPEAT_METRICS:
            values = [metric[name] for metric in metrics]
            finite = [float(value) for value in values if value is not None]
            if not finite:
                case_result[name] = {
                    "values": values,
                    "min": None,
                    "max": None,
                    "median": None,
                    "mad": None,
                    "maximum_absolute_repeat_delta": 0.0,
                }
            else:
                case_result[name] = {"values": values, **repeat_statistics(finite)}
                max_noise[name] = max(
                    max_noise[name],
                    case_result[name]["maximum_absolute_repeat_delta"],
                )
        reference = telemetry(rows[0][case])
        array_equal = []
        raw_deltas = []
        for repeat_rows in rows[1:]:
            current = telemetry(repeat_rows[case])
            equal = all(
                name in current
                and np.array_equal(reference[name], current[name], equal_nan=True)
                for name in reference
            )
            raw_delta = telemetry_max_abs_delta(reference, current)
            array_equal.append(equal)
            raw_deltas.append(raw_delta)
            maximum_raw_telemetry_delta = max(maximum_raw_telemetry_delta, raw_delta)
            all_arrays_equal = all_arrays_equal and equal
        per_case[case] = {
            "metrics": case_result,
            "telemetry_array_equal_to_repeat_1": array_equal,
            "telemetry_max_abs_delta_to_repeat_1": raw_deltas,
        }
    return {
        "status": "PASS",
        "training_started": False,
        "repeat_count": len(repeats),
        "EVALUATOR_REPEATABILITY": "DETERMINISTIC" if all_arrays_equal else "MEASURED_VARIANCE",
        "all_telemetry_arrays_bitwise_equal": all_arrays_equal,
        "maximum_raw_telemetry_repeat_delta": maximum_raw_telemetry_delta,
        "maximum_repeat_noise_by_metric": max_noise,
        "per_case": per_case,
    }


def pairing_report(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    baseline_audit: dict[str, Any],
    candidate_audit: dict[str, Any],
    repeatability: dict[str, Any],
) -> dict[str, Any]:
    baseline_rows = rows_by_case(baseline)
    candidate_rows = rows_by_case(candidate)
    baseline_audit_rows = rows_by_case(baseline_audit)
    candidate_audit_rows = rows_by_case(candidate_audit)
    case_order_baseline = [row["case"] for row in baseline["rows"]]
    case_order_candidate = [row["case"] for row in candidate["rows"]]
    commands_equal = all(
        np.array_equal(
            telemetry(baseline_rows[case])["requested_command"],
            telemetry(candidate_rows[case])["requested_command"],
        )
        for case in case_order_baseline
    )
    snapshot_equal = {
        case: baseline_audit["case_reset_snapshots"][case]["sha256"]
        == candidate_audit["case_reset_snapshots"][case]["sha256"]
        for case in case_order_baseline
    }
    checks = {
        "seed_equal": baseline.get("seed") == candidate.get("seed") == baseline_audit.get("seed") == candidate_audit.get("seed"),
        "num_envs_equal": baseline.get("num_envs") == candidate.get("num_envs") == 16,
        "case_order_equal": case_order_baseline == case_order_candidate == baseline_audit["case_order"] == candidate_audit["case_order"],
        "command_arrays_equal": commands_equal,
        "command_duration_equal": all(
            baseline_rows[case]["five_second"]["duration_s"]
            == candidate_rows[case]["five_second"]["duration_s"]
            == 5.0
            for case in case_order_baseline
        ),
        "evaluation_duration_equal": baseline_audit["evaluation_duration_s"] == candidate_audit["evaluation_duration_s"] == 5.0,
        "reset_state_hash_equal": all(snapshot_equal.values()),
        "reset_contract_equal": baseline_audit["reset_contract"] == candidate_audit["reset_contract"],
        "history_initialization_equal": baseline_audit["reset_contract"]["history_initialization"] == candidate_audit["reset_contract"]["history_initialization"],
        "domain_randomization_disabled": baseline_audit["reset_contract"]["domain_randomization"] is False and candidate_audit["reset_contract"]["domain_randomization"] is False,
        "observation_noise_disabled": baseline_audit["reset_contract"]["observation_noise"] is False and candidate_audit["reset_contract"]["observation_noise"] is False,
        "physics_contract_equal": baseline_audit["physics_contract"] == candidate_audit["physics_contract"],
        "physics_dt_equal": baseline_audit["physics_dt_s"] == candidate_audit["physics_dt_s"] == 0.005,
        "control_dt_equal": baseline_audit["control_dt_s"] == candidate_audit["control_dt_s"] == 0.02,
        "decimation_equal": baseline_audit["decimation"] == candidate_audit["decimation"] == 4,
        "base_checkpoint_provenance_equal": baseline["source"]["base_checkpoint_provenance"] == candidate["source"]["base_checkpoint_provenance"],
        "command_harness_pass": baseline.get("command_harness_status") == candidate.get("command_harness_status") == baseline_audit.get("command_harness_status") == candidate_audit.get("command_harness_status") == "PASS",
    }
    paired_cases = {}
    aggregate_deltas = {}
    for case in case_order_baseline:
        base_scalar = scalar_metrics(baseline_rows[case])
        candidate_scalar = scalar_metrics(candidate_rows[case])
        aggregate_deltas[case] = scalar_delta(candidate_scalar, base_scalar)
        base_env = per_env_metrics(
            telemetry(baseline_audit_rows[case]),
            audit_trace(baseline_audit, case),
            tuple(baseline_audit_rows[case]["command"]),
        )
        candidate_env = per_env_metrics(
            telemetry(candidate_audit_rows[case]),
            audit_trace(candidate_audit, case),
            tuple(candidate_audit_rows[case]["command"]),
        )
        paired_cases[case] = {
            "command": baseline_rows[case]["command"],
            "reset_history_pairing_valid": snapshot_equal[case],
            "baseline_per_env": base_env,
            "candidate_per_env": candidate_env,
            "candidate_minus_A0_per_env": paired_delta(candidate_env, base_env),
            "candidate_minus_supplied_A0_aggregate": aggregate_deltas[case],
            "causal_interpretation_allowed": snapshot_equal[case],
        }
    stand_a0 = scalar_metrics(baseline_rows["stand"])
    return {
        "status": "PASS" if all(checks.values()) else "FAIL",
        "training_started": False,
        "pairing_checks": checks,
        "reset_state_hash_by_case_equal": snapshot_equal,
        "history_pairing_diagnosis": {
            "classification": "CROSS_CASE_ACTION_HISTORY_LEAK",
            "direct_rl_env_reset_calls_get_observations": True,
            "census_calls_get_observations_again_after_reset": True,
            "local_reset_clears_history": True,
            "local_reset_clears_previous_action": True,
            "local_reset_clears_actions": False,
            "get_observations_copies_actions_to_previous_action": True,
            "nonzero_history_frames_after_census_reset": 2,
            "stand_hash_equal": snapshot_equal["stand"],
            "nonstand_hash_mismatch_count": sum(
                not snapshot_equal[case] for case in case_order_baseline if case != "stand"
            ),
        },
        "supplied_A0_stand": {
            "horizontal_speed": stand_a0["horizontal_speed"],
            "abs_yaw_rate": stand_a0["abs_yaw_rate"],
            "root_height_p01": stand_a0["root_height_p01"],
            "termination_event_count": stand_a0["termination_event_count"],
            "unique_env_failure_count": stand_a0["unique_env_failure_count"],
        },
        "aggregate_delta_by_case": aggregate_deltas,
        "paired_delta_by_case_and_env": paired_cases,
        "repeat_noise_context": repeatability["maximum_repeat_noise_by_metric"],
    }


def equivalence_report(
    baseline: dict[str, Any],
    candidate: dict[str, Any],
    repeatability: dict[str, Any],
    pairing_status: str,
) -> dict[str, Any]:
    baseline_rows = rows_by_case(baseline)
    candidate_rows = rows_by_case(candidate)
    root_noise = repeatability["maximum_repeat_noise_by_metric"]["root_height_p01"]
    per_anchor = {}
    for case in ANCHOR_CASES:
        base = scalar_metrics(baseline_rows[case])
        current = scalar_metrics(candidate_rows[case])
        root = root_height_equivalence(
            base["root_height_p01"], current["root_height_p01"], root_noise
        )
        termination_ok = current["termination_event_count"] <= base["termination_event_count"]
        unique_ok = current["unique_env_failure_count"] <= base["unique_env_failure_count"]
        per_anchor[case] = {
            "A0_root_height_p01": base["root_height_p01"],
            "candidate_root_height_p01": current["root_height_p01"],
            "candidate_minus_A0_root_height_p01": current["root_height_p01"] - base["root_height_p01"],
            "root_height_equivalence": root,
            "termination_delta": current["termination_event_count"] - base["termination_event_count"],
            "unique_failure_delta": current["unique_env_failure_count"] - base["unique_env_failure_count"],
            "termination_hard_gate_pass": termination_ok,
            "unique_failure_hard_gate_pass": unique_ok,
            "preservation_pass": root["preservation_pass"] and termination_ok and unique_ok,
        }
    base_stand = scalar_metrics(baseline_rows["stand"])
    current_stand = scalar_metrics(candidate_rows["stand"])
    horizontal_margin = stand_equivalence_margin(
        repeatability["maximum_repeat_noise_by_metric"]["horizontal_speed"]
    )
    yaw_margin = stand_equivalence_margin(
        repeatability["maximum_repeat_noise_by_metric"]["abs_yaw_rate"]
    )
    stand = {
        "A0_horizontal_speed": base_stand["horizontal_speed"],
        "candidate_horizontal_speed": current_stand["horizontal_speed"],
        "horizontal_delta": current_stand["horizontal_speed"] - base_stand["horizontal_speed"],
        "horizontal_equivalence": horizontal_margin,
        "horizontal_relative_preservation_pass": bool(
            horizontal_margin["evaluator_valid"]
            and current_stand["horizontal_speed"]
            <= base_stand["horizontal_speed"] + horizontal_margin["equivalence_margin"]
        ),
        "A0_abs_yaw_rate": base_stand["abs_yaw_rate"],
        "candidate_abs_yaw_rate": current_stand["abs_yaw_rate"],
        "yaw_delta": current_stand["abs_yaw_rate"] - base_stand["abs_yaw_rate"],
        "yaw_equivalence": yaw_margin,
        "yaw_relative_preservation_pass": bool(
            yaw_margin["evaluator_valid"]
            and current_stand["abs_yaw_rate"]
            <= base_stand["abs_yaw_rate"] + yaw_margin["equivalence_margin"]
        ),
        "A0_absolute_capability_pass": bool(
            base_stand["horizontal_speed"] <= STAND_ABSOLUTE_QUALIFICATION
            and base_stand["abs_yaw_rate"] <= STAND_ABSOLUTE_QUALIFICATION
        ),
        "candidate_absolute_capability_pass": bool(
            current_stand["horizontal_speed"] <= STAND_ABSOLUTE_QUALIFICATION
            and current_stand["abs_yaw_rate"] <= STAND_ABSOLUTE_QUALIFICATION
        ),
        "absolute_qualification_threshold": STAND_ABSOLUTE_QUALIFICATION,
        "R0_preservation_reference_threshold": R0_STAND_THRESHOLD,
    }
    evaluator_valid = bool(
        all(item["root_height_equivalence"]["evaluator_valid"] for item in per_anchor.values())
        and horizontal_margin["evaluator_valid"]
        and yaw_margin["evaluator_valid"]
    )
    relative_pass = bool(
        pairing_status == "PASS"
        and evaluator_valid
        and all(item["preservation_pass"] for item in per_anchor.values())
        and stand["horizontal_relative_preservation_pass"]
        and stand["yaw_relative_preservation_pass"]
    )
    return {
        "status": "PASS",
        "training_started": False,
        "height_termination_threshold": HEIGHT_TERMINATION_THRESHOLD,
        "root_height_equivalence_margin_m": min(
            item["root_height_equivalence"]["delta_h_practical"]
            for item in per_anchor.values()
        ),
        "evaluator_valid_for_gate": evaluator_valid,
        "anchor_preservation_relative": "PASS" if relative_pass else "FAIL",
        "stand_absolute_capability": "PASS" if stand["candidate_absolute_capability_pass"] else "FAIL",
        "stand": stand,
        "per_anchor": per_anchor,
    }


def residual_report(candidate_audit: dict[str, Any], baseline_audit: dict[str, Any], training_metrics: dict[str, Any]) -> dict[str, Any]:
    all_residual = []
    all_base = []
    all_final = []
    per_command = {}
    per_joint = []
    for case in candidate_audit["case_order"]:
        trace = audit_trace(candidate_audit, case)
        residual = np.asarray(trace["residual_action"], dtype=np.float64)
        base_action = np.asarray(trace["base_lower_action"], dtype=np.float64)
        final_action = np.asarray(trace["final_lower_action"], dtype=np.float64)
        absolute = np.abs(residual)
        all_residual.append(residual)
        all_base.append(base_action)
        all_final.append(final_action)
        ratio = np.linalg.norm(residual, axis=-1) / np.maximum(
            np.linalg.norm(base_action, axis=-1), 1.0e-8
        )
        per_command[case] = {
            "residual_p99": float(np.quantile(absolute, 0.99)),
            "residual_max": float(absolute.max()),
            "residual_to_base_norm_ratio_p99": float(np.quantile(ratio, 0.99)),
            "residual_saturation_fraction": float(np.mean(absolute >= 0.99)),
            "final_minus_same_state_A0_action_mse": float(
                np.mean(np.square(final_action - base_action))
            ),
        }
    residual = np.concatenate([value.reshape(-1, 15) for value in all_residual])
    base_action = np.concatenate([value.reshape(-1, 15) for value in all_base])
    final_action = np.concatenate([value.reshape(-1, 15) for value in all_final])
    absolute = np.abs(residual)
    ratio = np.linalg.norm(residual, axis=-1) / np.maximum(
        np.linalg.norm(base_action, axis=-1), 1.0e-8
    )
    for joint in range(15):
        per_joint.append(
            {
                "joint_index": joint,
                "residual_p99": float(np.quantile(absolute[:, joint], 0.99)),
                "residual_max": float(absolute[:, joint].max()),
            }
        )
    baseline_stand = audit_trace(baseline_audit, "stand")
    candidate_stand = audit_trace(candidate_audit, "stand")
    baseline_env_yaw = np.abs(np.mean(baseline_stand["root_yaw_rate"], axis=0))
    candidate_env_yaw = np.abs(np.mean(candidate_stand["root_yaw_rate"], axis=0))
    yaw_delta = candidate_env_yaw - baseline_env_yaw
    positive = np.clip(yaw_delta, 0.0, None)
    ordered = np.sort(positive)[::-1]
    top_quarter_fraction = float(
        ordered[: max(1, len(ordered) // 4)].sum() / max(positive.sum(), 1.0e-12)
    )
    reset_equal = (
        baseline_audit["case_reset_snapshots"]["stand"]["sha256"]
        == candidate_audit["case_reset_snapshots"]["stand"]["sha256"]
    )
    if not reset_equal:
        yaw_classification = "C. RESET_OR_HISTORY_DIFFERENCE"
    elif top_quarter_fraction >= 0.50:
        yaw_classification = "D. MINORITY_ENV_OUTLIERS_DOMINATE"
    elif int(np.count_nonzero(yaw_delta > 0.0)) > len(yaw_delta) // 2:
        yaw_classification = "E. MAJORITY_ENV_CONSISTENT_DRIFT"
    elif per_command["stand"]["residual_p99"] > 0.0:
        yaw_classification = "B. RESIDUAL_ADDED"
    else:
        yaw_classification = "A. PRESENT_IN_A0"
    return {
        "status": "PASS",
        "training_started": False,
        "residual_scale": 1.0,
        "residual_action": {
            "p50": float(np.quantile(absolute, 0.50)),
            "p90": float(np.quantile(absolute, 0.90)),
            "p99": float(np.quantile(absolute, 0.99)),
            "max": float(absolute.max()),
        },
        "residual_to_base_action_norm_ratio": {
            "p50": float(np.quantile(ratio, 0.50)),
            "p90": float(np.quantile(ratio, 0.90)),
            "p99": float(np.quantile(ratio, 0.99)),
            "max": float(ratio.max()),
        },
        "final_minus_same_state_A0_action_mse": float(
            np.mean(np.square(final_action - base_action))
        ),
        "residual_saturation_fraction": float(np.mean(absolute >= 0.99)),
        "per_joint": per_joint,
        "per_command": per_command,
        "training_metric_cross_check": {
            "residual_action": training_metrics["residual_action"],
            "action_mse_to_frozen_official_policy": training_metrics["action_mse_to_frozen_official_policy"],
            "kl_to_frozen_official_policy": training_metrics["kl_to_frozen_official_policy"],
        },
        "stand_step_aligned": {
            "A0_action": "base_lower_action",
            "residual_action": "residual_action",
            "final_action": "final_lower_action",
            "root_yaw_rate": "root_yaw_rate",
            "projected_gravity": "projected_gravity",
            "root_height": "root_height",
            "foot_contacts": "foot_contact",
            "trace_path": candidate_audit["audit_paths"]["stand"],
            "reset_history_hash_equal": reset_equal,
            "per_env_A0_abs_yaw_rate": baseline_env_yaw.tolist(),
            "per_env_candidate_abs_yaw_rate": candidate_env_yaw.tolist(),
            "per_env_candidate_minus_A0_abs_yaw_rate": yaw_delta.tolist(),
            "positive_yaw_delta_top_quarter_fraction": top_quarter_fraction,
            "positive_yaw_delta_env_count": int(np.count_nonzero(yaw_delta > 0.0)),
            "classification": yaw_classification,
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--repeat", type=Path, action="append", required=True)
    parser.add_argument("--baseline-audit", type=Path, required=True)
    parser.add_argument("--candidate-audit", type=Path, required=True)
    parser.add_argument("--training-metrics", type=Path, required=True)
    args = parser.parse_args()
    if len(args.repeat) != 3:
        raise ValueError("CP1.10E requires exactly three independent A0 repeats")
    baseline = load_json(args.baseline)
    candidate = load_json(args.candidate)
    repeats = [load_json(path) for path in args.repeat]
    baseline_audit = load_json(args.baseline_audit)
    candidate_audit = load_json(args.candidate_audit)
    training_metrics = load_json(args.training_metrics)

    repeatability = repeatability_report(repeats)
    pairing = pairing_report(
        baseline,
        candidate,
        baseline_audit,
        candidate_audit,
        repeatability,
    )
    equivalence = equivalence_report(
        baseline,
        candidate,
        repeatability,
        pairing["status"],
    )
    residual = residual_report(candidate_audit, baseline_audit, training_metrics)
    evaluator_valid = equivalence["evaluator_valid_for_gate"]
    relative_pass = equivalence["anchor_preservation_relative"] == "PASS"
    A0_absolute_pass = equivalence["stand"]["A0_absolute_capability_pass"]
    aggregate_delta = pairing["aggregate_delta_by_case"]
    termination_delta = int(
        sum(row["termination_event_count"] for row in aggregate_delta.values())
    )
    unique_failure_delta = int(
        sum(row["unique_env_failure_count"] for row in aggregate_delta.values())
    )
    maximum_root_height_regression = max(
        0.0,
        max(
            -aggregate_delta[case]["root_height_p01"] for case in ANCHOR_CASES
        ),
    )
    if pairing["status"] != "PASS":
        classification = "BASELINE_PAIRING_INVALID"
        next_action = "REPAIR_PAIRING_HARNESS_AND_REPEAT_E0"
    elif not evaluator_valid:
        classification = "EVALUATOR_VARIANCE_TOO_HIGH"
        next_action = "STABILIZE_EVALUATOR_BEFORE_ANY_TRAINING"
    elif relative_pass and A0_absolute_pass:
        classification = "GATE_ARTIFACT_RELATIVE_PRESERVATION_PASS"
        next_action = "REQUEST_AUTHORIZATION_TO_RESUME_ORIGINAL_D10_TO_R0_ITERATION_20"
    elif relative_pass:
        classification = "A0_ABSOLUTE_STAND_FAILURE_BUT_RELATIVE_PRESERVATION_PASS"
        next_action = "DESIGN_ZERO_INITIALIZED_STAND_AND_MOTION_RESIDUAL_HEADS_FROM_A0"
    else:
        classification = "TRUE_RESIDUAL_ANCHOR_REGRESSION"
        next_action = "DESIGN_SELECTIVE_ANCHOR_REGULARIZATION_MICRO_PILOT_FROM_A0"
    review = {
        "status": "PASS_REVIEW_COMPLETED",
        "CP1_10E_REVIEW_STATUS": classification,
        "TRAINING_AUTHORIZED": "NO",
        "RECOMMENDED_NEXT_ACTION": next_action,
        "PAIRED_A0_STAND_HORIZONTAL_SPEED": pairing["supplied_A0_stand"]["horizontal_speed"],
        "PAIRED_A0_STAND_YAW_RATE": pairing["supplied_A0_stand"]["abs_yaw_rate"],
        "R0_STAND_HORIZONTAL_DELTA": equivalence["stand"]["horizontal_delta"],
        "R0_STAND_YAW_DELTA": equivalence["stand"]["yaw_delta"],
        "MAX_ROOT_HEIGHT_P01_REGRESSION_M": maximum_root_height_regression,
        "ROOT_HEIGHT_EQUIVALENCE_MARGIN_M": equivalence["root_height_equivalence_margin_m"],
        "TERMINATION_DELTA": termination_delta,
        "UNIQUE_FAILURE_DELTA": unique_failure_delta,
        "ANCHOR_ONLY_TERMINATION_DELTA": int(
            sum(aggregate_delta[case]["termination_event_count"] for case in ANCHOR_CASES)
        ),
        "ANCHOR_ONLY_UNIQUE_FAILURE_DELTA": int(
            sum(aggregate_delta[case]["unique_env_failure_count"] for case in ANCHOR_CASES)
        ),
        "RESIDUAL_P99": residual["residual_action"]["p99"],
        "RESIDUAL_SATURATION_FRACTION": residual["residual_saturation_fraction"],
        "OFFICIAL_LOWER_FROZEN": True,
        "UPPER_ACTOR_FROZEN": True,
        "BOX_USED": False,
        "CP3_STARTED": False,
        "AGILE_IMPORTED": False,
        "reward_modified": False,
        "residual_scale_modified": False,
        "candidate_added": False,
    }
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    atomic_json(REPORT_ROOT / "paired_anchor_audit.json", pairing)
    atomic_json(REPORT_ROOT / "evaluator_repeatability.json", repeatability)
    atomic_json(REPORT_ROOT / "equivalence_contract.json", equivalence)
    atomic_json(REPORT_ROOT / "residual_behavior_audit.json", residual)
    atomic_json(REPORT_ROOT / "review_status.json", review)

    stage_path = REPO / "reports/cp1_10d/stage_R0.json"
    stage = load_json(stage_path)
    stage.pop("end_iteration", None)
    stage["planned_end_iteration"] = 20
    stage["iterations_actually_completed"] = 10
    stage["failed_gate_iteration"] = 10
    stage["last_valid_checkpoint_iteration"] = (
        10
        if classification in {
            "GATE_ARTIFACT_RELATIVE_PRESERVATION_PASS",
            "A0_ABSOLUTE_STAND_FAILURE_BUT_RELATIVE_PRESERVATION_PASS",
        }
        else 0
    )
    atomic_json(stage_path, stage)
    print(json.dumps(review, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
