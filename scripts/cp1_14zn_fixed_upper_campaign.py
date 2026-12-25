#!/usr/bin/env python3
"""Canary-gated fixed-upper official-teacher comparison."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")


def atomic(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def run_worker(root: Path, output: Path, report: Path, case: str, duration: float, settle: float, log: Path) -> tuple[int, dict]:
    command = [str(PYTHON), str(REPO / "scripts/cp1_14zn_fixed_upper_teacher_worker.py"), "--case", case, "--duration", str(duration), "--settle", str(settle), "--output", str(output), "--report", str(report)]
    with log.open("a") as stream:
        stream.write("START " + case + ": " + " ".join(command) + "\n")
        completed = subprocess.run(command, cwd=REPO, env={**os.environ, "PYTHONPATH": f"{REPO}/scripts:{REPO}/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"}, stdout=stream, stderr=subprocess.STDOUT, timeout=900, check=False)
        stream.write(f"END {case}: rc={completed.returncode}\n")
    payload = json.loads(report.read_text()) if report.is_file() else {"status": "FAILED", "error": "report_missing"}
    return completed.returncode, payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=Path("/root/autodl-tmp"))
    args = parser.parse_args()
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    output_root = args.output_root.resolve(); log = root / "driver.log"
    status = {"stage": "FIXED_UPPER_CANARY", "status": "RUNNING", "training_started": False, "formal_cases_started": False, "updated_at": time.time()}
    atomic(root / "status.json", status)
    canary_rc, canary = run_worker(root, root / "fixed_upper_canary.mp4", root / "fixed_upper_canary.json", "canary", 2.0, 0.5, log)
    canary_pass = bool(canary_rc == 0 and canary.get("status") == "PASS" and canary.get("result_complete") and canary.get("upper_target_constant_pass") and not canary.get("upper_arm_swing_detected"))
    if not canary_pass:
        final = {"status": "FIXED_UPPER_CANARY_FAILED", "result_complete": False, "formal_cases_started": False, "training_started": False, "canary": canary, "canary_return_code": canary_rc, "failure_reason": "upper target was not constant or arm swing was detected"}
        atomic(root / "fixed_upper_vx_comparison.json", final); atomic(output_root / "fixed_upper_vx_comparison.json", final)
        status.update({"stage": "FAILED_CANARY", "status": "FAILED", "formal_cases_started": False, "updated_at": time.time()}); atomic(root / "status.json", status)
        return 1
    status.update({"stage": "FORMAL_CASES", "formal_cases_started": True, "updated_at": time.time()}); atomic(root / "status.json", status)
    rows = {}
    for case, filename in (("vx_0p1", "fixed_upper_vx_0p1.mp4"), ("vx_0p5", "fixed_upper_vx_0p5.mp4")):
        rc, payload = run_worker(root, output_root / filename, root / f"{case}.json", case, 12.0, 2.0, log)
        rows[case] = payload
        if rc != 0 or payload.get("status") != "PASS" or not payload.get("result_complete"):
            final = {"status": "FIXED_UPPER_FORMAL_FAILED", "result_complete": False, "formal_cases_started": True, "training_started": False, "canary": canary, "cases": rows, "failure_case": case, "return_code": rc}
            atomic(root / "fixed_upper_vx_comparison.json", final); atomic(output_root / "fixed_upper_vx_comparison.json", final)
            status.update({"stage": "FAILED_FORMAL", "status": "FAILED", "updated_at": time.time()}); atomic(root / "status.json", status)
            return 1
    compare = [str(PYTHON), str(REPO / "scripts/cp1_14zm_video_compare.py"), "--vx01", str(output_root / "fixed_upper_vx_0p1.mp4"), "--vx05", str(output_root / "fixed_upper_vx_0p5.mp4"), "--output", str(output_root / "fixed_upper_vx_0p1_vs_0p5.mp4"), "--report", str(root / "fixed_upper_vx_0p1_vs_0p5.json")]
    with log.open("a") as stream:
        stream.write("START comparison: " + " ".join(compare) + "\n")
        comparison_rc = subprocess.run(compare, cwd=REPO, env={**os.environ, "PYTHONPATH": f"{REPO}/scripts:{REPO}/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"}, stdout=stream, stderr=subprocess.STDOUT, timeout=300, check=False).returncode
    comparison = json.loads((root / "fixed_upper_vx_0p1_vs_0p5.json").read_text()) if (root / "fixed_upper_vx_0p1_vs_0p5.json").is_file() else {"status": "FAILED"}
    initial_hashes = {case: rows[case].get("initial_state_hash") for case in rows}
    final = {"status": "PASS" if comparison_rc == 0 and comparison.get("result_complete") else "FAILED", "result_complete": bool(comparison_rc == 0 and comparison.get("result_complete")), "policy": "official_onnx_teacher_lower_fixed_upper_target", "training_started": False, "formal_cases_started": True, "seed": 35, "same_physics_config": True, "deterministic": True, "no_box": True, "no_force": True, "randomization": False, "latency": False, "canary": canary, "cases": rows, "initial_state_hashes": initial_hashes, "initial_state_match_pass": len(set(initial_hashes.values())) == 1, "comparison_video": comparison, "generated_at": time.time()}
    atomic(root / "fixed_upper_vx_comparison.json", final); atomic(output_root / "fixed_upper_vx_comparison.json", final)
    status.update({"stage": "COMPLETED" if final["result_complete"] else "FAILED", "status": "COMPLETED" if final["result_complete"] else "FAILED", "updated_at": time.time(), "formal_cases_started": True}); atomic(root / "status.json", status)
    return 0 if final["result_complete"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
