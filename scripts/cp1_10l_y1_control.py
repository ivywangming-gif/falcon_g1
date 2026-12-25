#!/usr/bin/env python3
"""CPU-only status, gate, and classification helper for CP1.10L Y1."""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
K0A = REPO / "reports/cp1_10k/k0a_summary.json"
K0B = REPO / "reports/cp1_10k/k0b_summary.json"
COMMANDS = {
    "stand": (0.0, 0.0, 0.0),
    "yaw_pos_0.1": (0.0, 0.0, 0.1),
    "yaw_neg_0.1": (0.0, 0.0, -0.1),
    "vx_pos_0.2": (0.2, 0.0, 0.0),
}
SEEDS = {"stand": 1710, "vx_pos_0.2": 1711, "yaw_pos_0.1": 1713, "yaw_neg_0.1": 1714}


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def baseline_rows() -> dict[str, dict]:
    rows = {}
    for path in (K0A, K0B):
        for row in load(path)["cases"]:
            rows[row["case"]] = row["I11_steady"]
    return rows


def candidate_rows(report: dict) -> dict[str, dict]:
    return {row["case"]: row["metrics"]["steady_state_0_5_to_2s"] for row in report["cases"]}


def yaw_primary(row: dict, command: float) -> dict[str, float]:
    signed = float(row["actual_yaw_rate"]["mean"])
    return {
        "signed_mean": signed,
        "command_error": abs(signed - command),
        "rmse": float(row["yaw_rmse"]),
        "integrated_error": float(row["integrated_yaw_error"]),
        "wrong_sign_fraction": float(row["wrong_sign_fraction"]),
    }


def assess(candidate_path: Path, output: Path, stage: str) -> int:
    report = load(candidate_path)
    baseline = baseline_rows()
    candidate = candidate_rows(report)
    missing = set(COMMANDS) - set(candidate)
    if report.get("status") != "PASS" or missing:
        result = {"status": "FAIL", "stage": stage, "reason": "EVALUATOR_FAILURE_OR_MISSING_CASES", "missing_cases": sorted(missing), "continue_authorized": False}
        atomic(output, result)
        return 1

    checks = {}
    checks["termination_not_increased"] = all(candidate[n]["termination_count"] <= baseline[n]["termination_count"] for n in COMMANDS)
    checks["unique_failure_not_increased"] = all(candidate[n]["unique_failure_count"] <= baseline[n]["unique_failure_count"] for n in COMMANDS)
    checks["no_nonfinite"] = all(candidate[n]["nonfinite_count"] == 0 for n in COMMANDS)
    checks["no_action_clipping_jump"] = all(candidate[n]["action_clip_fraction"] <= baseline[n]["action_clip_fraction"] + 0.01 for n in COMMANDS)
    checks["no_torque_saturation_jump"] = all(candidate[n]["torque_saturation_fraction"] <= baseline[n]["torque_saturation_fraction"] + 0.01 for n in COMMANDS)
    checks["root_height_normal"] = all(candidate[n]["root_height_min"] >= max(0.55, baseline[n]["root_height_min"] - 0.05) for n in COMMANDS)
    checks["stand_horizontal_anchor"] = candidate["stand"]["horizontal_speed"]["mean"] <= baseline["stand"]["horizontal_speed"]["mean"] + 0.02
    checks["stand_yaw_anchor"] = candidate["stand"]["abs_yaw_rate"]["mean"] <= baseline["stand"]["abs_yaw_rate"]["mean"] + 0.02
    checks["vx_rmse_anchor"] = candidate["vx_pos_0.2"]["vx_rmse"] <= baseline["vx_pos_0.2"]["vx_rmse"] * 1.10
    checks["vx_wrong_sign_anchor"] = candidate["vx_pos_0.2"]["wrong_sign_fraction"] <= baseline["vx_pos_0.2"]["wrong_sign_fraction"] + 0.10
    checks["vx_cross_axis_no_order_jump"] = candidate["vx_pos_0.2"]["abs_vy"]["mean"] <= max(0.05, baseline["vx_pos_0.2"]["abs_vy"]["mean"] * 10.0)
    checks["vx_yaw_drift_no_order_jump"] = candidate["vx_pos_0.2"]["abs_yaw_rate"]["mean"] <= max(0.10, baseline["vx_pos_0.2"]["abs_yaw_rate"]["mean"] * 10.0)
    checks["residual_p99_no_order_jump"] = all(candidate[n]["residual_action"]["p99"] <= max(baseline[n]["residual_action"]["p99"] * 10.0, baseline[n]["residual_action"]["p99"] + 0.10) for n in COMMANDS)
    def baseline_action(row):
        return row.get("final_29dof_action", row.get("final_action"))
    checks["action_p99_no_order_jump"] = all(candidate[n]["final_29dof_action"]["p99"] <= max(baseline_action(baseline[n])["p99"] * 10.0, baseline_action(baseline[n])["p99"] + 0.10) for n in COMMANDS)
    checks["command_reset_history_contract"] = all(
        row["canonical_seed"] == SEEDS[row["case"]]
        and row["stochastic_sample_call_count"] == 0
        and max(row["command_harness_max_error"].values()) == 0.0
        and bool(row["reset_snapshot"].get("reset_state_hash"))
        and bool(row["reset_snapshot"].get("history_hash"))
        for row in report["cases"]
    )
    yaw = {}
    for name in ("yaw_pos_0.1", "yaw_neg_0.1"):
        command = COMMANDS[name][2]
        before = yaw_primary(baseline[name], command)
        after = yaw_primary(candidate[name], command)
        improvement = {key: (before[key] - after[key]) / max(before[key], 1.0e-12) for key in ("command_error", "rmse", "integrated_error")}
        yaw[name] = {"I11": before, stage: after, "fractional_improvement": improvement}
        checks[f"{name}_command_error_not_worse_10pct"] = after["command_error"] <= before["command_error"] * 1.10
        checks[f"{name}_rmse_not_worse_10pct"] = after["rmse"] <= before["rmse"] * 1.10
    checks["no_evidence_yaw_pushed_continuously_wrong"] = all(
        yaw[name][stage]["command_error"] <= yaw[name]["I11"]["command_error"] * 1.10
        for name in ("yaw_pos_0.1", "yaw_neg_0.1")
    )
    safety = all(checks.values())
    result = {
        "status": "PASS" if safety else "FAIL",
        "stage": stage,
        "continue_authorized": safety,
        "checks": checks,
        "yaw_learning": yaw,
        "baseline_source": [str(K0A), str(K0B)],
        "candidate_report": str(candidate_path),
        "candidate_metrics": candidate,
        "population_metrics": {name: candidate[name]["population_threshold"] for name in COMMANDS},
        "negative_direction_required_for_safety": False,
    }
    atomic(output, result)
    return 0 if safety else 2


def finalize(plus2: Path, plus4: Path | None, output: Path) -> int:
    p2 = load(plus2)
    if p2.get("status") != "PASS" or plus4 is None or not plus4.exists():
        classification = "Y1_REGRESSION_EARLY_STOP" if p2.get("status") == "FAIL" else "Y1_TRAINING_OR_EVALUATOR_FAILURE"
        result = {"status": "COMPLETE", "classification": classification, "plus2": p2, "plus4": None}
        atomic(output, result)
        return 0
    p4 = load(plus4)
    if p4.get("status") != "PASS":
        classification = "Y1_REGRESSION_EARLY_STOP"
    else:
        pos = p4["yaw_learning"]["yaw_pos_0.1"]
        neg = p4["yaw_learning"]["yaw_neg_0.1"]
        pos_improvement = pos["fractional_improvement"]["command_error"]
        neg_improvement = neg["fractional_improvement"]["command_error"]
        neg_moved = neg["PLUS4"]["signed_mean"] < neg["I11"]["signed_mean"]
        neg_near_zero = neg["PLUS4"]["signed_mean"] <= max(0.0, neg["I11"]["signed_mean"] * 0.60)
        if pos_improvement >= 0.05 and neg_improvement >= 0.05 and neg_moved and neg_near_zero:
            classification = "Y1_PROMISING_BIDIRECTIONAL_LEARNING"
        elif pos_improvement >= 0.05 or neg_improvement >= 0.05 or neg_moved or (pos_improvement > 0 and neg_improvement > 0):
            classification = "Y1_PROMISING_PARTIAL_LEARNING"
        else:
            classification = "Y1_SAFE_NO_CLEAR_LEARNING"
    result = {"status": "COMPLETE", "classification": classification, "plus2": p2, "plus4": p4}
    atomic(output, result)
    return 0


def failure(output: Path, stage: str, reason: str) -> int:
    atomic(output, {"status": "COMPLETE", "classification": "Y1_TRAINING_OR_EVALUATOR_FAILURE", "failed_stage": stage, "reason": reason})
    return 0


def update_status(path: Path, args: argparse.Namespace) -> None:
    payload = load(path) if path.exists() else {}
    payload.update({"updated_unix": time.time(), "status": args.status, "stage": args.stage, "current_iteration": args.iteration, "latest_checkpoint": args.checkpoint or None, "return_code": args.return_code, "early_stop_reason": args.reason or None})
    atomic(path, payload)


def heartbeat(status_path: Path, heartbeat_path: Path, peak_path: Path) -> None:
    status = load(status_path) if status_path.exists() else {}
    query = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"], capture_output=True, text=True, check=False)
    rows = []
    total = 0.0
    for line in query.stdout.splitlines():
        parts = [item.strip() for item in line.split(",")]
        if len(parts) == 2:
            try:
                rows.append({"pid": int(parts[0]), "used_memory_mib": float(parts[1])})
                total += float(parts[1])
            except ValueError:
                pass
    previous = load(peak_path).get("gpu_peak_memory_mib", 0.0) if peak_path.exists() else 0.0
    atomic(peak_path, {"gpu_peak_memory_mib": max(previous, total)})
    atomic(heartbeat_path, {"heartbeat_unix": time.time(), "stage": status.get("stage"), "current_iteration": status.get("current_iteration"), "latest_checkpoint": status.get("latest_checkpoint"), "gpu_processes": rows, "gpu_memory_mib": total, "gpu_peak_memory_mib": max(previous, total)})


def main() -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    gate = sub.add_parser("gate")
    gate.add_argument("--candidate", type=Path, required=True); gate.add_argument("--output", type=Path, required=True); gate.add_argument("--stage", choices=("PLUS2", "PLUS4"), required=True)
    final = sub.add_parser("finalize")
    final.add_argument("--plus2", type=Path, required=True); final.add_argument("--plus4", type=Path); final.add_argument("--output", type=Path, required=True)
    failed = sub.add_parser("failure")
    failed.add_argument("--output", type=Path, required=True); failed.add_argument("--stage", required=True); failed.add_argument("--reason", required=True)
    status = sub.add_parser("status")
    status.add_argument("--path", type=Path, required=True); status.add_argument("--status", required=True); status.add_argument("--stage", required=True); status.add_argument("--iteration", type=int, required=True); status.add_argument("--checkpoint", default=""); status.add_argument("--return-code", type=int, default=0); status.add_argument("--reason", default="")
    beat = sub.add_parser("heartbeat")
    beat.add_argument("--status-path", type=Path, required=True); beat.add_argument("--heartbeat-path", type=Path, required=True); beat.add_argument("--peak-path", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "gate": return assess(args.candidate, args.output, args.stage)
    if args.command == "finalize": return finalize(args.plus2, args.plus4, args.output)
    if args.command == "failure": return failure(args.output, args.stage, args.reason)
    if args.command == "status": update_status(args.path, args); return 0
    heartbeat(args.status_path, args.heartbeat_path, args.peak_path); return 0


if __name__ == "__main__":
    raise SystemExit(main())
