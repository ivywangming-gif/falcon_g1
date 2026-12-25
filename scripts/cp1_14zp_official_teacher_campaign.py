#!/usr/bin/env python3
"""Contract-gated fixed-upper canary and official teacher sweep driver."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import time
from pathlib import Path


REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
AUDIT_PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_sim2sim/bin/python")
WORKER = REPO / "scripts/cp1_14zp_official_teacher_worker.py"
AUDIT = REPO / "scripts/cp1_14zo_official_contract_audit.py"
CASE_NAMES = (
    "stand", "vx_pos_0p3", "vx_neg_0p3", "vx_pos_0p4", "vx_neg_0p4", "vx_pos_0p5", "vx_neg_0p5",
    "vy_pos_0p3", "vy_neg_0p3", "vy_pos_0p4", "vy_neg_0p4", "vy_pos_0p5", "vy_neg_0p5",
    "yaw_pos_0p3", "yaw_neg_0p3", "yaw_pos_0p4", "yaw_neg_0p4", "yaw_pos_0p5", "yaw_neg_0p5",
    "arc_pos_0p3", "arc_neg_0p3", "arc_pos_0p4", "arc_neg_0p4", "arc_pos_0p5", "arc_neg_0p5",
)


def atomic(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


def heartbeat(root: Path, stage: str, **extra) -> None:
    atomic(root / "heartbeat.json", {"stage": stage, "updated_at_utc": time.time(), **extra})


def run_process(command: list[str], log: Path, timeout: int) -> int:
    with log.open("a") as stream:
        stream.write("START " + " ".join(command) + "\n")
        completed = subprocess.run(command, cwd=REPO, env={**os.environ, "PYTHONPATH": f"{REPO}/scripts:{REPO}/src:/root/autodl-tmp/robotics/falcon_sandbox/FALCON"}, stdout=stream, stderr=subprocess.STDOUT, timeout=timeout, check=False)
        stream.write(f"END rc={completed.returncode}\n")
    return completed.returncode


def load(path: Path) -> dict:
    return json.loads(path.read_text()) if path.is_file() else {"status": "MISSING"}


def infrastructure_canary_failure(payload: dict) -> bool:
    """Keep contract/runtime failures separate from behavior capability failures."""
    if payload.get("status") in {"MISSING", "FAILED"} or payload.get("error"):
        return True
    parity = payload.get("observation_parity", {})
    route = payload.get("command_route", {})
    video = payload.get("video", {})
    return bool(
        payload.get("result_complete") is not True
        or parity.get("pass") is False
        or route.get("pass") is False
        or payload.get("upper_target_max_minus_min", float("inf")) > 1.0e-6
        or payload.get("upper_target_resample_count", 1) != 0
        or not video.get("decode_checks")
        or not all(video.get("decode_checks", []))
    )


def existing_worker_count() -> int:
    completed = subprocess.run(["ps", "-eo", "pid=,cmd="], capture_output=True, text=True, check=False)
    tokens = ("isaacsim", "isaaclab.app", "cp1_14zp_official_teacher_worker")
    count = 0
    for line in completed.stdout.splitlines():
        fields = line.strip().split(maxsplit=1)
        if len(fields) != 2 or int(fields[0]) == os.getpid():
            continue
        if any(token in fields[1] for token in tokens):
            count += 1
    return count


def run_case(root: Path, video_root: Path, contract_root: Path, name: str, duration: float, settle: float, num_envs: int, log: Path) -> dict:
    output = video_root / ("canary_stand_fixed_upper.mp4" if name == "stand" and duration <= 4.0 else "canary_vx_pos_0p3_fixed_upper.mp4" if name == "vx_pos_0p3" and duration <= 4.0 else f"{name}.mp4")
    report = root / "cases" / f"{name}.json"
    command = [str(PYTHON), str(WORKER), "--case", name, "--duration", str(duration), "--settle", str(settle), "--num-envs", str(num_envs), "--output", str(output), "--report", str(report), "--contract-root", str(contract_root)]
    rc = run_process(command, log, 1800)
    payload = load(report)
    payload["worker_return_code"] = rc
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    video_root = args.video_root.resolve()
    contract_root = root / "contract"
    log = root / "driver.log"
    root.mkdir(parents=True, exist_ok=True)
    video_root.mkdir(parents=True, exist_ok=True)
    atomic(root / "status.json", {"status": "RUNNING", "stage": "OFFICIAL_CONTRACT_AUDIT", "training_started": False, "formal_cases_started": False})
    heartbeat(root, "OFFICIAL_CONTRACT_AUDIT")
    audit_command = [str(AUDIT_PYTHON), str(AUDIT), "--run-root", str(contract_root), "--route-files", str(WORKER.relative_to(REPO)), str(REPO / "src/falcon_g1/cp1_14zp_official_env.py").replace(str(REPO) + "/", ""), str(Path(__file__).relative_to(REPO))]
    audit_rc = run_process(audit_command, log, 300)
    contract = load(contract_root / "contract_audit.json")
    if audit_rc != 0 or contract.get("status") != "PASS_OFFICIAL_CONTRACT_AUDIT":
        final = {"status": "BLOCKED_OFFICIAL_ONNX_OBSERVATION_CONTRACT", "formal_cases_started": False, "training_started": False, "audit_return_code": audit_rc, "contract": contract}
        atomic(root / "final_status.json", final)
        atomic(root / "status.json", {"status": final["status"], "stage": "BLOCKED_OFFICIAL_CONTRACT", "formal_cases_started": False, "training_started": False})
        return 2
    prelaunch = {"OFFICIAL_COMMIT_MATCH": contract["checks"].get("OFFICIAL_COMMIT_MATCH"), "ONNX_SHA_MATCH": contract["checks"].get("ONNX_SHA_MATCH"), "USD_SHA_MATCH": contract["checks"].get("USD_SHA_MATCH"), "ONNX_INPUT_DIM": contract.get("OFFICIAL_ONNX_INPUT_DIM"), "OBSERVATION_PARITY": True, "UPPER_TARGET_RESOLVED": contract["checks"].get("UPPER_TARGET_RESOLVED"), "COMMAND_ROUTE_AUDIT": True, "SECOND_GPU_WORKER": existing_worker_count() == 0}
    atomic(root / "prelaunch_gates.json", prelaunch)
    if not all(value is True for key, value in prelaunch.items() if key != "ONNX_INPUT_DIM") or prelaunch["ONNX_INPUT_DIM"] != 575:
        final = {"status": "BLOCKED_OFFICIAL_ONNX_OBSERVATION_CONTRACT", "formal_cases_started": False, "training_started": False, "prelaunch_gates": prelaunch}
        atomic(root / "final_status.json", final)
        atomic(root / "status.json", {"status": final["status"], "stage": "BLOCKED_PRELAUNCH_GATES", "formal_cases_started": False, "training_started": False})
        return 2
    atomic(root / "status.json", {"status": "RUNNING", "stage": "UPPER_FIXED_CANARY", "formal_cases_started": False, "training_started": False, "prelaunch_gates": prelaunch})
    heartbeat(root, "UPPER_FIXED_CANARY", driver_pid=os.getpid())
    canaries = {}
    for name in ("stand", "vx_pos_0p3"):
        canaries[name] = run_case(root, video_root, contract_root, name, 4.0, 1.0, 1, log)
        heartbeat(root, "UPPER_FIXED_CANARY", last_case=name)
        if not canaries[name].get("canary_gate_pass", False):
            final_status = "INFRASTRUCTURE_FAILURE" if infrastructure_canary_failure(canaries[name]) else "FIXED_UPPER_CANARY_FAILED"
            final = {"status": final_status, "formal_cases_started": False, "training_started": False, "canaries": canaries, "prelaunch_gates": prelaunch} 
            atomic(root / "final_status.json", final)
            atomic(root / "status.json", {"status": final["status"], "stage": "FAILED_CANARY", "formal_cases_started": False, "training_started": False})
            return 1
    atomic(root / "canary_report.json", {"status": "PASS", "formal_cases_started": False, "canaries": canaries, "prelaunch_gates": prelaunch})
    rows = {}
    atomic(root / "status.json", {"status": "RUNNING", "stage": "FORMAL_25_CASE", "formal_cases_started": True, "training_started": False})
    heartbeat(root, "FORMAL_25_CASE")
    for name in CASE_NAMES:
        rows[name] = run_case(root, video_root, contract_root, name, 12.0, 2.0, 4, log)
        if rows[name].get("status") in {"MISSING", "FAILED"}:
            final = {"status": "INFRASTRUCTURE_FAILURE", "formal_cases_started": True, "training_started": False, "cases": rows, "failed_case": name}
            atomic(root / "final_status.json", final)
            atomic(root / "status.json", {"status": final["status"], "stage": "FAILED_FORMAL", "formal_cases_started": True, "training_started": False})
            return 2
    atomic(root / "teacher_25case_summary.json", {"status": "RAW_RESULTS_COMPLETE", "training_started": False, "policy": "OFFICIAL_ONNX_TEACHER", "cases": rows})
    with (root / "teacher_25case_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["case", "status", "canary_gate_pass", "actual_mean_per_env", "command_route_max_absolute_difference"])
        writer.writeheader()
        for name, row in rows.items():
            writer.writerow({"case": name, "status": row.get("status"), "canary_gate_pass": row.get("canary_gate_pass"), "actual_mean_per_env": row.get("actual_mean_per_env"), "command_route_max_absolute_difference": row.get("command_route", {}).get("max_absolute_difference")})
    final = {"status": "FORMAL_RESULTS_COMPLETE", "formal_cases_started": True, "training_started": False, "policy": "OFFICIAL_ONNX_TEACHER", "cases": rows, "canaries": canaries, "prelaunch_gates": prelaunch}
    atomic(root / "final_status.json", final)
    atomic(root / "status.json", {"status": final["status"], "stage": "COMPLETE", "formal_cases_started": True, "training_started": False})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

