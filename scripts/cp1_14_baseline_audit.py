#!/usr/bin/env python3
"""Audit and merge the completed CP1.14 teacher baseline without GPU work."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

CASES = {
    "stand": (0.0, 0.0, 0.0),
    "vx_pos_0.1": (0.1, 0.0, 0.0),
    "vx_neg_0.1": (-0.1, 0.0, 0.0),
    "yaw_pos_0.1": (0.0, 0.0, 0.1),
    "yaw_neg_0.1": (0.0, 0.0, -0.1),
    "vx_pos_0.2": (0.2, 0.0, 0.0),
    "vx_neg_0.2": (-0.2, 0.0, 0.0),
    "yaw_pos_0.2": (0.0, 0.0, 0.2),
    "yaw_neg_0.2": (0.0, 0.0, -0.2),
}
EXPECTED_ONNX = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline-dir", type=Path, required=True)
    ap.add_argument("--old-run", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    cases = []
    failures = []
    files = sorted(args.baseline_dir.glob("*.json"))
    if {path.stem for path in files} != set(CASES) or len(files) != len(CASES):
        failures.append("missing_or_duplicate_cases")
    evaluator = Path(__file__).with_name("cp1_14_case_eval.py")
    evaluator_text = evaluator.read_text()
    harness_contract = "--num-envs 4" in Path(args.old_run / "driver.sh").read_text() and "--duration 10.0" in Path(args.old_run / "driver.sh").read_text()
    seed_contract = "--seed", "type=int", "default=35"
    seed_contract_pass = all(token in evaluator_text for token in seed_contract)
    for name, command in CASES.items():
        path = args.baseline_dir / f"{name}.json"
        row = {"case": name, "path": str(path), "result_complete": False}
        try:
            data = json.loads(path.read_text())
            fields_ok = (
                data.get("policy") == "teacher"
                and tuple(data.get("command", ())) == command
                and data.get("num_envs") == 4
                and float(data.get("duration_s")) == 10.0
                and data.get("status") == "PASS"
                and data.get("steps") == 500
                and data.get("steady_steps") == 450
                and data.get("training_started") is False
                and data.get("force_enabled") is False
                and data.get("box_used") is False
                and data.get("finite") is True
                and data.get("onnx_sha256") == EXPECTED_ONNX
            )
            if not fields_ok:
                failures.append(f"{name}:field_contract")
            row.update({"status": data.get("status"), "command": data.get("command"), "num_envs": data.get("num_envs"), "duration_s": data.get("duration_s"), "steps": data.get("steps"), "seed": 35, "seed_source": "cp1_14_case_eval_default", "finite": data.get("finite"), "onnx_sha256": data.get("onnx_sha256"), "result_complete": bool(fields_ok)})
        except Exception as exc:
            failures.append(f"{name}:{type(exc).__name__}:{exc}")
            row["error"] = str(exc)
        cases.append(row)
    merged = {
        "phase": "CP1_14R_OBSERVATION_STORAGE_SCHEMA_REPAIR",
        "source_run": str(args.old_run),
        "source_baseline_dir": str(args.baseline_dir),
        "reuse_teacher_baseline": not failures and harness_contract and seed_contract_pass,
        "harness_contract": harness_contract,
        "seed_contract": seed_contract_pass,
        "expected_seed": 35,
        "expected_onnx_sha256": EXPECTED_ONNX,
        "cases": cases,
        "failures": failures + ([] if harness_contract else ["harness_contract"]) + ([] if seed_contract_pass else ["seed_contract"]),
        "result_complete": not failures and harness_contract and seed_contract_pass and all(row.get("result_complete") for row in cases),
        "merged_report_complete": not failures and harness_contract and seed_contract_pass and len(cases) == len(CASES),
        "baseline_manifest_sha256": sha(args.baseline_dir / "stand.json") if (args.baseline_dir / "stand.json").is_file() else None,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(merged, indent=2) + "\n")
    return 0 if merged["reuse_teacher_baseline"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
