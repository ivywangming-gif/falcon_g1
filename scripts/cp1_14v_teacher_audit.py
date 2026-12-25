#!/usr/bin/env python3
"""Build a manifest from actual CP1.14W case artifacts and process records."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from cp1_14v_artifact_contract import atomic_write_json, case_is_valid, completion_summary

CASES = {
    "stand": (0.0, 0.0, 0.0),
    "vx_pos_0.1": (0.1, 0.0, 0.0), "vx_neg_0.1": (-0.1, 0.0, 0.0),
    "yaw_pos_0.1": (0.0, 0.0, 0.1), "yaw_neg_0.1": (0.0, 0.0, -0.1),
    "vx_pos_0.2": (0.2, 0.0, 0.0), "vx_neg_0.2": (-0.2, 0.0, 0.0),
    "yaw_pos_0.2": (0.0, 0.0, 0.2), "yaw_neg_0.2": (0.0, 0.0, -0.2),
}
EXPECTED_ONNX = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_process_results(path: Path) -> dict[str, dict]:
    records = {}
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                records[row["case"]] = row
    return records


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--process-results", type=Path, required=True)
    args = parser.parse_args()
    process = read_process_results(args.process_results)
    rows = []
    failures = []
    expected_names = set(CASES)
    actual_names = {p.stem for p in args.input_dir.glob("*.json")}
    duplicate_names = []
    missing_names = sorted(expected_names - actual_names)
    unexpected_names = sorted(actual_names - expected_names)
    for name, command in CASES.items():
        path = (args.input_dir / f"{name}.json").resolve(strict=False)
        proc = process.get(name, {})
        data = None
        parseable = False
        if path.is_file():
            try:
                data = json.loads(path.read_text())
                parseable = isinstance(data, dict)
            except Exception as exc:
                failures.append(f"{name}:json_parse:{type(exc).__name__}")
        valid, reasons = case_is_valid(
            data, case=name, policy="teacher", command=command,
            expected_onnx=EXPECTED_ONNX, return_code=proc.get("return_code"),
        )
        if not parseable and "missing_json" not in reasons:
            reasons.append("json_not_parseable")
        if not valid:
            failures.append(f"{name}:" + ",".join(reasons))
        rows.append({
            "case": name, "path": str(path), "sha256": sha256(path) if path.is_file() else None,
            "return_code": proc.get("return_code"), "status": data.get("status") if data else None,
            "result_complete": data.get("result_complete") if data else False, "valid": valid,
            "invalid_reason": reasons, "output_exists": path.is_file(), "json_parseable": parseable,
        })
    valid_count = sum(int(row["valid"]) for row in rows)
    completion = completion_summary([row["valid"] for row in rows], len(CASES))
    report = {
        "phase": "CP1_14W_EVALUATOR_ARTIFACT_PATH_AND_COMPLETION_CONTRACT_REPAIR",
        "teacher_only": True, "training_started": False, "expected_onnx_sha256": EXPECTED_ONNX,
        "cases_planned": len(CASES), "cases_attempted": sum(1 for name in CASES if name in process),
        "case_processes_exited": sum(1 for name in CASES if name in process and process[name].get("return_code") is not None),
        "case_processes_rc0": sum(1 for name in CASES if process.get(name, {}).get("return_code") == 0),
        "case_output_files_present": sum(int(row["output_exists"]) for row in rows),
        "case_json_parseable": sum(int(row["json_parseable"]) for row in rows),
        "case_result_complete": sum(int(row["result_complete"]) for row in rows),
        "valid_cases": completion["valid_cases"], "completed": completion["completed"], "result_complete_count": completion["result_complete_count"],
        "invalid_cases": len(CASES) - valid_count, "missing_cases": missing_names,
        "duplicate_cases": duplicate_names, "unexpected_cases": unexpected_names,
        "cases": rows, "failures": failures,
        "result_complete": valid_count == len(CASES) and not failures,
        "status": completion["status"] if not failures or valid_count < len(CASES) else "FAILED",
        "classification": completion["classification"] if not failures or valid_count < len(CASES) else "PARTIAL_TEACHER_EVALUATION",
    }
    atomic_write_json(args.output, report)
    return 0 if report["result_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
