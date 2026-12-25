#!/usr/bin/env python3
"""Freeze and execute the bounded S1P posture/recipe pilot matrix.

This program owns no training semantics.  It only validates the prerequisite
smokes, freezes the resolved capacity in the already-created six-run plan, and
runs the six independent, fixed-duration workers sequentially.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
WORKER = REPO / "scripts/push_falcon_s1p_worker.py"
SMOKE_PATHS = {
    "architecture_A": "smoke/architecture_A/s1p_architecture_smoke_A.json",
    "architecture_B": "smoke/architecture_B/s1p_architecture_smoke_B.json",
    "physical_P1": "smoke/physical_P1_native_target_fix/s1p_physical_smoke_P1.json",
    "physical_P2": "smoke/physical_P2_native_target_fix/s1p_physical_smoke_P2.json",
    "physical_P3": "smoke/physical_P3_native_target_fix/s1p_physical_smoke_P3.json",
    "tiny_A": "smoke/tiny_A/s1p_tiny_smoke_A.json",
    "tiny_B": "smoke/tiny_B/s1p_tiny_smoke_B.json",
}


def read_json(path: Path) -> dict:
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def digest(payload: dict) -> str:
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def prerequisite_report(run_root: Path) -> dict:
    results = {}
    for label, relative in SMOKE_PATHS.items():
        path = run_root / relative
        if not path.is_file():
            raise RuntimeError(f"S1P_REQUIRED_SMOKE_MISSING:{label}:{path}")
        result = read_json(path)
        if result.get("status") != "PASS":
            raise RuntimeError(f"S1P_REQUIRED_SMOKE_FAILED:{label}")
        results[label] = {"status": result["status"], "path": str(path.resolve())}
    return {
        "stage": "S1P_SMOKE_REPORT",
        "status": "PASS",
        "selected_smokes": results,
        "superseded_attempts": [{
            "path": str((run_root / "smoke/physical_P1/s1p_physical_smoke_P1.json").resolve()),
            "status": "FAIL",
            "cause": "S1P upper native reference-target mapping omitted before the corrected smoke rerun",
        }],
        "corrective_change": "official native upper target = ref_upper_dof_pos + 0.25 * upper_action",
    }


def freeze(run_root: Path, num_envs: int) -> dict:
    if num_envs not in (1024, 2048):
        raise RuntimeError(f"S1P_CAPACITY_NOT_ALLOWED:{num_envs}")
    report = prerequisite_report(run_root)
    write_json(run_root / "s1p_smoke_report.json", report)
    plan_path = run_root / "s1p_six_run_plan.json"
    plan = read_json(plan_path)
    if plan.get("status") != "FROZEN" or len(plan.get("runs", [])) != 6:
        raise RuntimeError("S1P_SIX_RUN_PLAN_INVALID")
    expected = ["P1A", "P1B", "P2A", "P2B", "P3A", "P3B"]
    if [run["run_id"] for run in plan["runs"]] != expected:
        raise RuntimeError("S1P_SIX_RUN_ORDER_MUTATED")
    existing = plan.get("num_envs")
    if existing is not None and int(existing) != num_envs:
        raise RuntimeError(f"S1P_CAPACITY_MUTATION_FORBIDDEN:{existing}:{num_envs}")
    plan["num_envs"] = num_envs
    plan["capacity_preflight"] = "PASS"
    plan["worker"] = str(WORKER.resolve())
    plan["python"] = str(PYTHON)
    write_json(plan_path, plan)
    frozen = {
        "stage": "PUSH_FALCON_S1P_SWEEP",
        "status": "FROZEN",
        "plan": plan,
        "plan_sha256": digest(plan),
        "smoke_report": str((run_root / "s1p_smoke_report.json").resolve()),
        "no_retuning_during_sweep": True,
        "case_timeout_s": 660,
    }
    write_json(run_root / "s1p_sweep_frozen_config.json", frozen)
    return frozen


def run_sweep(run_root: Path) -> int:
    frozen_path = run_root / "s1p_sweep_frozen_config.json"
    if not frozen_path.is_file():
        raise RuntimeError("S1P_SWEEP_NOT_FROZEN")
    frozen = read_json(frozen_path)
    if frozen.get("status") != "FROZEN":
        raise RuntimeError("S1P_SWEEP_FROZEN_STATUS_INVALID")
    prerequisite_report(run_root)
    plan = read_json(run_root / "s1p_six_run_plan.json")
    if digest(plan) != frozen.get("plan_sha256"):
        raise RuntimeError("S1P_SWEEP_PLAN_MUTATION_FORBIDDEN")
    if not PYTHON.is_file() or not WORKER.is_file():
        raise RuntimeError("S1P_SWEEP_EXECUTABLE_MISSING")

    progress_path = run_root / "s1p_sweep_progress.json"
    records = []
    write_json(progress_path, {"status": "RUNNING", "started_unix_s": time.time(), "records": records, "frozen_config": str(frozen_path.resolve())})
    for run in plan["runs"]:
        case_root = run_root / "pilots" / run["run_id"]
        case_root.mkdir(parents=True, exist_ok=True)
        log_path = case_root / "worker.log"
        command = [
            str(PYTHON), str(WORKER), "--mode", "pilot", "--run-root", str(case_root),
            "--seed-config", str(run_root / "s1p_seed_selection.json"),
            "--recipe-config", str(run_root / "s1p_policy_recipes.json"),
            "--posture", run["seed"], "--recipe", run["recipe"], "--num-envs", str(plan["num_envs"]),
            "--seed", "20260814", "--wall-seconds", str(run["wall_seconds"]),
        ]
        started = time.time()
        record = {"run_id": run["run_id"], "posture": run["seed"], "recipe": run["recipe"], "status": "RUNNING", "started_unix_s": started, "case_root": str(case_root.resolve()), "command": command}
        records.append(record)
        write_json(progress_path, {"status": "RUNNING", "started_unix_s": records[0]["started_unix_s"], "records": records, "frozen_config": str(frozen_path.resolve())})
        try:
            with log_path.open("w") as log:
                completed = subprocess.run(command, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, timeout=660, check=False)
            worker_status_path = case_root / "pilot_status.json"
            worker_status = read_json(worker_status_path) if worker_status_path.is_file() else {}
            record.update({"return_code": completed.returncode, "worker_status": worker_status.get("status", "MISSING"), "updates": worker_status.get("updates"), "elapsed_wall_s": time.time() - started})
            record["status"] = "COMPLETE" if completed.returncode == 0 and worker_status.get("status") == "COMPLETE" else "INVALID"
        except subprocess.TimeoutExpired:
            record.update({"status": "INVALID", "reason": "HARD_CASE_TIMEOUT", "elapsed_wall_s": time.time() - started})
        except BaseException as exc:
            record.update({"status": "INVALID", "reason": repr(exc), "traceback": traceback.format_exc(), "elapsed_wall_s": time.time() - started})
        write_json(progress_path, {"status": "RUNNING", "started_unix_s": records[0]["started_unix_s"], "records": records, "frozen_config": str(frozen_path.resolve())})

    fields = ["run_id", "posture", "recipe", "status", "worker_status", "return_code", "updates", "elapsed_wall_s", "case_root"]
    summary_path = run_root / "s1p_six_run_summary.csv"
    with summary_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{name: record.get(name) for name in fields} for record in records])
    status = "COMPLETE" if all(record["status"] == "COMPLETE" for record in records) else "COMPLETE_WITH_INVALID_CASES"
    write_json(progress_path, {"status": status, "completed_unix_s": time.time(), "records": records, "summary_csv": str(summary_path.resolve()), "frozen_config": str(frozen_path.resolve())})
    print("S1P_SWEEP_RESULT=" + status, flush=True)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--freeze-num-envs", type=int)
    parser.add_argument("--run", action="store_true")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    if (args.freeze_num_envs is None) == (not args.run):
        parser.error("provide exactly one of --freeze-num-envs or --run")
    if args.freeze_num_envs is not None:
        frozen = freeze(run_root, args.freeze_num_envs)
        print("S1P_SWEEP_FROZEN=" + json.dumps({"num_envs": frozen["plan"]["num_envs"], "plan_sha256": frozen["plan_sha256"]}), flush=True)
        return 0
    return run_sweep(run_root)


if __name__ == "__main__":
    raise SystemExit(main())
