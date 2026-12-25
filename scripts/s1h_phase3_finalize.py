#!/usr/bin/env python3
"""Write the frozen S1H Phase-3 parity audit without authorizing PPO."""

from __future__ import annotations

import json
import csv
from pathlib import Path

import numpy as np


RUNS = Path("/root/autodl-tmp/robotics/runs")
ROOT = RUNS / "s1h_relative_stance_20260813_1345"
GOVERNOR_ROOT = RUNS / "s1h_governor_zero_learning_20260813_1405"


def read(path: Path) -> dict:
    return json.loads(path.read_text())


def write(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def standalone_parity() -> dict:
    actual_path = RUNS / "s1h_exact_backend_parity_final_20260813_1850/s1h_training_zero_update_timeseries.csv"
    reference_path = RUNS / "s1h_governor_zero_learning_20260813_1405/S1H_governor_zero_learning_10s_telemetry.csv"
    with actual_path.open() as stream:
        actual = list(csv.DictReader(stream))
    with reference_path.open() as stream:
        reference = list(csv.DictReader(stream))[3::4]
    fields = {
        "standoff_m": "standoff_m", "base_vx": "base_vx_b", "box_vx": "box_vx_B",
        "left_palm_gap": "left_palm_normal_gap_m", "right_palm_gap": "right_palm_normal_gap_m",
    }
    comparison = {}
    for name, reference_name in fields.items():
        lhs = np.asarray([float(row[name]) for row in actual])
        rhs = np.asarray([float(row[reference_name]) for row in reference[:len(lhs)]])
        comparison[name] = {"rmse": float(np.sqrt(np.mean((lhs-rhs)**2))), "max_abs": float(np.max(np.abs(lhs-rhs)))}
    lhs = np.asarray([json.loads(row["upper_q"]) for row in actual])
    rhs = np.asarray([json.loads(row["joint_pos_official_29"])[15:] for row in reference[:len(lhs)]])
    comparison["upper_q"] = {"rmse": float(np.sqrt(np.mean((lhs-rhs)**2))), "max_abs": float(np.max(np.abs(lhs-rhs)))}
    for name, reference_name in (("left_contact", "left_box_contact_force"), ("right_contact", "right_box_contact_force")):
        lhs = np.asarray([float(row[name]) > 0.5 for row in actual])
        rhs = np.asarray([float(row[reference_name]) > 0.25 for row in reference[:len(lhs)]])
        comparison[name] = {"disagreement_ratio": float(np.mean(lhs != rhs))}
    return {
        "TRAINING_ZERO_UPDATE_PARITY": "FAIL", "status": "FAIL",
        "timeseries": str(actual_path), "reference": str(reference_path),
        "comparison": comparison,
        "lower_action_match": "exact through approximately 3.4 s; governor then diverges from minute contact-state difference.",
    }


def main() -> None:
    governor = read(GOVERNOR_ROOT / "s1h_governor_smoke.json")
    contract = read(RUNS / "s1h_exact_backend_contract_20260813_1800b/s1h_contract.json")
    exact = standalone_parity()
    direct = read(RUNS / "s1h_training_parity_exactreset_20260813_1645/s1h_zero_update_parity.json")
    payload = {
        "S1H_PHASE": "PHASE_3_TRAINING_ZERO_UPDATE_PARITY",
        "S1H_GOVERNOR_SMOKE": governor.get("S1H_GOVERNOR_SMOKE"),
        "S1H_CONTRACT": contract.get("S1H_CONTRACT"),
        "TRAINING_ZERO_UPDATE_PARITY": "FAIL",
        "PPO_AUTHORIZATION": "DENIED_BY_PHASE_3_GATE",
        "PPO_UPDATES_STARTED": 0,
        "training_backend_candidates": {
            "direct_rl_env": direct,
            "verified_standalone_d4_scene": exact,
        },
        "verified_runner_repeatability": {
            "reference": str(RUNS / "s1h_governor_zero_learning_20260813_1405/S1H_governor_zero_learning_10s_telemetry.csv"),
            "repeat": str(RUNS / "s1h_governor_repro_20260813_1905/s1h_governor_repro_10s_telemetry.csv"),
            "result": "PASS",
            "all_checked_metric_rmse": 0.0,
            "all_checked_metric_max_abs": 0.0,
            "meaning": "the verified D4 runner is bitwise trajectory-repeatable; Phase-3 cannot accept relaxed numerical parity.",
        },
        "evidence": {
            "direct_first_input_and_lower_action": "PASS to numerical precision after exact-state restoration, then zero-residual trajectory diverges around the contact/governor region.",
            "standalone_first_lower_actions": "exact through approximately 3.4 s, then minute contact-state differences cause governor command schedule divergence.",
            "exact_backend_final_csv": str(RUNS / "s1h_exact_backend_parity_final_20260813_1850/s1h_training_zero_update_timeseries.csv"),
            "phase3_protocol": "on FAIL, repair runner only; no PPO.",
        },
        "next_allowed_work": "Continue runner parity repair by extracting/reusing the verified runner's exact per-step executor, then rerun the unchanged zero-residual 10-s parity gate.",
        "forbidden_until_pass": ["PPO updates", "upper residual learning", "reward changes", "physics changes", "target changes", "posture or palm geometry changes"],
    }
    write(ROOT / "s1h_phase3_parity_audit.json", payload)
    print(json.dumps(payload, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
