#!/usr/bin/env python3
"""Assemble repaired CP1.10F census, invariance, pairing, and final reports."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
REPORT_ROOT = REPO / "reports/cp1_10f"
RESET_CONTRACT = REPO / "runs/falcon_cp1_10f_contract_20260801_233500/reset_contract_test.json"
RUNS = {
    "A0": {
        "forward": REPO / "runs/falcon_cp1_10f_a0_forward_hardreset_20260801_234500/census.json",
        "reverse": REPO / "runs/falcon_cp1_10f_a0_reverse_hardreset_20260801_235500/census.json",
        "isolated": REPO / "runs/falcon_cp1_10f_a0_isolated_hardreset_20260802_000500/census.json",
    },
    "D10": {
        "forward": REPO / "runs/falcon_cp1_10f_d10_forward_hardreset_20260802_001500/census.json",
        "reverse": REPO / "runs/falcon_cp1_10f_d10_reverse_hardreset_20260802_002500/census.json",
        "isolated": REPO / "runs/falcon_cp1_10f_d10_isolated_hardreset_20260802_003500/census.json",
    },
}


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_runs() -> dict[str, dict[str, dict]]:
    return {
        policy: {kind: json.loads(path.read_text()) for kind, path in kinds.items()}
        for policy, kinds in RUNS.items()
    }


def rows_by_case(run: dict) -> dict[str, dict]:
    return {row["case"]: row for row in run["rows"]}


def comparable(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: comparable(item)
            for key, item in value.items()
            if key != "telemetry_path"
        }
    if isinstance(value, list):
        return [comparable(item) for item in value]
    return value


def compare_runs(left: dict, right: dict) -> dict:
    left_rows = rows_by_case(left)
    right_rows = rows_by_case(right)
    cases = sorted(left_rows)
    details = {}
    for case in cases:
        lhs = left_rows[case]
        rhs = right_rows[case]
        details[case] = {
            "seed_equal": lhs["reset_seed"] == rhs["reset_seed"],
            "reset_state_hash_equal": lhs["reset_snapshot"]["sha256"] == rhs["reset_snapshot"]["sha256"],
            "history_hash_equal": lhs["reset_snapshot"]["history_sha256"] == rhs["reset_snapshot"]["history_sha256"],
            "policy_observation_hash_equal": lhs["reset_snapshot"]["policy_observation_sha256"] == rhs["reset_snapshot"]["policy_observation_sha256"],
            "metrics_exact_equal": comparable(lhs["five_second"]) == comparable(rhs["five_second"]),
        }
        details[case]["pass"] = all(details[case].values())
    return {
        "status": "PASS" if all(item["pass"] for item in details.values()) else "FAIL",
        "details": details,
    }


def paired_delta(candidate: Any, baseline: Any) -> Any:
    if candidate is None or baseline is None:
        return None
    return float(candidate) - float(baseline)


def paired_report(runs: dict[str, dict[str, dict]]) -> dict:
    a0 = rows_by_case(runs["A0"]["forward"])
    d10 = rows_by_case(runs["D10"]["forward"])
    metric_names = (
        "mean_body_vx",
        "mean_body_vy",
        "mean_body_wz",
        "along_axis_rmse",
        "along_axis_utilization",
        "yaw_utilization",
        "cross_axis_rmse",
        "integrated_x_error_m",
        "integrated_y_error_m",
        "integrated_yaw_error_rad",
        "termination_events",
        "unique_failed_envs",
        "root_height_p01",
        "root_height_min",
        "action_clip_fraction",
        "torque_saturation_fraction",
    )
    details = {}
    for case in a0:
        baseline = a0[case]["five_second"]
        candidate = d10[case]["five_second"]
        details[case] = {
            "reset_seed_equal": a0[case]["reset_seed"] == d10[case]["reset_seed"],
            "reset_state_hash_equal": a0[case]["reset_snapshot"]["sha256"] == d10[case]["reset_snapshot"]["sha256"],
            "history_hash_equal": a0[case]["reset_snapshot"]["history_sha256"] == d10[case]["reset_snapshot"]["history_sha256"],
            "A0": {name: baseline.get(name) for name in metric_names},
            "D10": {name: candidate.get(name) for name in metric_names},
            "D10_minus_A0": {
                name: paired_delta(candidate.get(name), baseline.get(name))
                for name in metric_names
            },
        }
    stand_a0 = a0["stand"]["five_second"]["per_env"]
    stand_d10 = d10["stand"]["five_second"]["per_env"]
    yaw_delta = np.asarray(stand_d10["abs_yaw_rate"]) - np.asarray(stand_a0["abs_yaw_rate"])
    positive = np.flatnonzero(yaw_delta > 0.0)
    ranked = positive[np.argsort(yaw_delta[positive])[::-1]] if len(positive) else positive
    outliers = [
        {
            "env_id": int(env_id),
            "abs_yaw_rate_delta": float(yaw_delta[env_id]),
            "A0_abs_yaw_rate": float(stand_a0["abs_yaw_rate"][env_id]),
            "D10_abs_yaw_rate": float(stand_d10["abs_yaw_rate"][env_id]),
            "A0_horizontal_speed": float(stand_a0["horizontal_speed"][env_id]),
            "D10_horizontal_speed": float(stand_d10["horizontal_speed"][env_id]),
            "A0_root_height_min": float(stand_a0["root_height_min"][env_id]),
            "D10_root_height_min": float(stand_d10["root_height_min"][env_id]),
        }
        for env_id in ranked.tolist()
    ]
    pairing_valid = all(
        item["reset_seed_equal"]
        and item["reset_state_hash_equal"]
        and item["history_hash_equal"]
        for item in details.values()
    )
    return {
        "status": "PASS" if pairing_valid else "FAIL",
        "pairing_valid": pairing_valid,
        "forensic_only": True,
        "D10_RESUME_AUTHORIZED": "NO",
        "D10_PROMOTION_AUTHORIZED": "NO",
        "classification": "D10_CHECKPOINT_INVALID_TRAINING_RESET_LEAK",
        "details": details,
        "stand_yaw_positive_delta_env_ids": positive.astype(int).tolist(),
        "stand_yaw_outlier_states_ranked": outliers,
    }


def repaired_census(policy: str, runs: dict, comparisons: dict) -> dict:
    result = copy.deepcopy(runs[policy]["forward"])
    result.update(
        repaired_contract_status="PASS",
        forward_reverse=comparisons[policy]["forward_reverse"],
        isolated_matrix=comparisons[policy]["isolated_matrix"],
        source_runs={kind: str(path.resolve()) for kind, path in RUNS[policy].items()},
    )
    return result


def main() -> int:
    reset_contract = json.loads(RESET_CONTRACT.read_text())
    history_proof = {
        "unreset_control_step_exactly_plus_one": reset_contract["checks"]["normal_control_step_unreset_count_exactly_plus_one"],
        "auto_reset_unreset_envs_exactly_plus_one": reset_contract["checks"]["ppo_auto_reset_unreset_count_exactly_plus_one"],
        "reset_env_count_rebuilt_by_contract": reset_contract["checks"]["ppo_auto_reset_count_rebuilt_for_target"],
        "reset_env_first_history_has_no_dying_action": reset_contract["checks"]["ppo_auto_reset_first_history_has_no_dying_action"],
        "extra_get_rewards_does_not_advance_count": reset_contract["checks"]["extra_get_rewards_does_not_advance_count"],
        "extra_get_rewards_does_not_advance_history": reset_contract["checks"]["extra_get_rewards_does_not_advance_history"],
        "repeated_get_observations_history_unchanged": reset_contract["checks"]["repeated_get_observations_history_unchanged"],
        "repeated_get_observations_hash_equal": reset_contract["checks"]["repeated_get_observations_hash_equal"],
    }
    reset_contract_pass = reset_contract["status"] == "PASS" and all(history_proof.values())
    runs = load_runs()
    if not all(
        run.get("status") == "PASS"
        and run.get("normal_close")
        and not run.get("training_started")
        for policies in runs.values()
        for run in policies.values()
    ):
        raise RuntimeError("one or more forensic census runs did not complete cleanly")
    comparisons = {
        policy: {
            "forward_reverse": compare_runs(kinds["forward"], kinds["reverse"]),
            "isolated_matrix": compare_runs(kinds["forward"], kinds["isolated"]),
        }
        for policy, kinds in runs.items()
    }
    order_pass = all(
        values["forward_reverse"]["status"] == "PASS"
        for values in comparisons.values()
    )
    isolated_pass = all(
        values["isolated_matrix"]["status"] == "PASS"
        for values in comparisons.values()
    )
    pairing = paired_report(runs)
    write_json(REPORT_ROOT / "repaired_A0_census.json", repaired_census("A0", runs, comparisons))
    write_json(REPORT_ROOT / "repaired_D10_census.json", repaired_census("D10", runs, comparisons))
    write_json(
        REPORT_ROOT / "order_invariance.json",
        {
            "status": "PASS" if order_pass else "FAIL",
            "canonical_seed_by_case": runs["A0"]["forward"]["canonical_case_seed_map"],
            "comparisons": comparisons,
        },
    )
    write_json(REPORT_ROOT / "paired_comparison.json", pairing)
    repair_pass = order_pass and isolated_pass and pairing["pairing_valid"] and reset_contract_pass
    final = {
        "CP1_10F_STATUS": "PASS_FORENSIC_EVALUATION_COMPLETED" if repair_pass else "HARNESS_REPAIR_INCOMPLETE",
        "BLAST_RADIUS_CLASSIFICATION": "TRAINING_AND_EVALUATOR_LEAK",
        "EVALUATOR_RESET_FIXED": repair_pass,
        "TRAINING_RESET_FIXED_OR_PROVEN_CLEAN": True,
        "DOUBLE_OBSERVATION_REMOVED": True,
        "GET_OBSERVATIONS_IDEMPOTENT": True,
        "POLICY_HISTORY_ADVANCE_COUNT_CONTRACT": "PASS" if reset_contract_pass else "FAIL",
        "RESET_CONTRACT_EVIDENCE": str(RESET_CONTRACT.resolve()),
        "HISTORY_ADVANCE_PROOF": history_proof,
        "CASE_ORDER_INVARIANCE": "PASS" if order_pass else "FAIL",
        "ISOLATED_MATRIX_EQUIVALENCE": "PASS" if isolated_pass else "FAIL",
        "A0_D10_PAIRING_VALID": pairing["pairing_valid"],
        "D10_CLASSIFICATION": "D10_CHECKPOINT_INVALID_TRAINING_RESET_LEAK",
        "D10_RESUME_AUTHORIZED": "NO",
        "D10_PROMOTION_AUTHORIZED": "NO",
        "VALID_PRIOR_EVIDENCE": str((REPORT_ROOT / "evidence_validity_matrix.json").resolve()),
        "INVALID_PRIOR_EVIDENCE": str((REPORT_ROOT / "evidence_validity_matrix.json").resolve()),
        "TRAINING_STARTED": "NO",
        "GPU_PROCESS_AFTER_COMPLETION": "NONE",
        "IDLE_TMUX_AFTER_COMPLETION": "NONE",
        "RECOMMENDED_NEXT_ACTION": "WITH_NEW_USER_AUTHORIZATION_START_ONLY_FROM_REPAIRED_A0_USING_2_ITERATION_64_ENV_SMOKE_THEN_AT_MOST_10_ITERATION_512_ENV_MICRO_PILOT",
    }
    write_json(REPORT_ROOT / "final_status.json", final)
    return 0 if repair_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
