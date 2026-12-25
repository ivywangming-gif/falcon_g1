#!/usr/bin/env python3
"""Evaluate the bounded Candidate C deterministic gate between I11 and Cx."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def load(path: Path) -> dict:
    return json.loads(path.read_text())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--stage", required=True)
    args = parser.parse_args()
    baseline = load(args.baseline)
    candidate = load(args.candidate)
    base_rows = {row["case"]: row for row in baseline["cases"]}
    cand_rows = {row["case"]: row for row in candidate["cases"]}
    rows = []
    anchor_pass = candidate.get("architecture_gate_leak") == "NO"
    safety_pass = candidate.get("status") == "PASS" and candidate.get("command_harness_status") == "PASS"
    yaw_pass = True
    for name, base in base_rows.items():
        row = cand_rows[name]
        base_error = abs(float(base["signed_yaw_mean"]) - float(base["requested_command"][2]))
        cand_error = abs(float(row["signed_yaw_mean"]) - float(row["requested_command"][2]))
        error_ratio = cand_error / max(base_error, 1.0e-9)
        no_worse = error_ratio <= 1.20
        if name.startswith("yaw_neg"):
            negative_not_worse = float(row["signed_yaw_mean"]) <= float(base["signed_yaw_mean"]) + 1.0e-6
        else:
            negative_not_worse = True
        yaw_pass &= no_worse and negative_not_worse
        rows.append({
            "case": name,
            "baseline_signed_yaw_mean": base["signed_yaw_mean"],
            "candidate_signed_yaw_mean": row["signed_yaw_mean"],
            "baseline_rmse": base["rmse"],
            "candidate_rmse": row["rmse"],
            "baseline_command_error": abs(float(base["signed_yaw_mean"]) - float(base["requested_command"][2])),
            "candidate_command_error": abs(float(row["signed_yaw_mean"]) - float(row["requested_command"][2])),
            "error_ratio": error_ratio,
            "command_error_not_worse_20_percent": no_worse,
            "negative_yaw_not_more_positive": negative_not_worse,
            "candidate_wrong_sign_fraction": row["wrong_sign_fraction"],
        })
        if name in {"stand", "vx_pos_0.2"}:
            anchor_pass &= row["action_delta_max_abs"] <= 1.0e-7
    gate_pass = safety_pass and anchor_pass and yaw_pass
    payload = {
        "status": "PASS" if gate_pass else "FAIL",
        "stage": args.stage,
        "safety_pass": safety_pass,
        "anchor_pass": anchor_pass,
        "architecture_gate_leak": candidate.get("architecture_gate_leak"),
        "yaw_quality_pass": yaw_pass,
        "rows": rows,
        "allow_o2": gate_pass,
        "criteria": {
            "anchor_action_delta_max_abs": 1.0e-7,
            "yaw_command_error_max_regression_ratio": 1.20,
            "negative_yaw_mean_must_not_be_more_positive": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    return 0 if gate_pass else 2


if __name__ == "__main__":
    raise SystemExit(main())
