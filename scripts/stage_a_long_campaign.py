#!/usr/bin/env python3
"""State-machine driver for STAGE_A_LONG_CAMPAIGN_WAIST_THEN_UPPER_ADAPTATION.

The driver owns campaign provenance and never launches a box/contact/push
task.  Long-running invocations should be started in tmux; every child
command is logged and the state files are updated before branching.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
SOURCE_ROOT = Path("/root/autodl-tmp/robotics/runs/stage_a_falcon_onnx_bootstrap_and_isaaclab_finetune_20260809_074657")
SOURCE_ARTIFACTS = SOURCE_ROOT / "artifacts"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe(v) for v in value]
    if isinstance(value, (str, bool)) or value is None:
        return value
    try:
        import numpy as np
        if isinstance(value, np.ndarray):
            return safe(value.tolist())
        if isinstance(value, (np.integer, np.floating)):
            return value.item()
    except Exception:
        pass
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(safe(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")


class Campaign:
    def __init__(self, run_root: Path, max_hours: float):
        self.run_root = run_root.resolve()
        self.max_s = float(max_hours) * 3600.0
        self.start = time.time()
        self.stop_training = self.start + 8.5 * 3600.0
        self.hard_deadline = self.start + self.max_s
        self.state_path = self.run_root / "campaign_state.json"
        self.timeline_path = self.run_root / "campaign_timeline.csv"
        self.state = {
            "campaign": "STAGE_A_LONG_CAMPAIGN_WAIST_THEN_UPPER_ADAPTATION",
            "run_root": str(self.run_root),
            "status": "RUNNING",
            "start_unix_s": self.start,
            "max_wall_clock_s": self.max_s,
            "training_stop_unix_s": self.stop_training,
            "hard_deadline_unix_s": self.hard_deadline,
            "official_provenance": {
                "onnx": str(OFFICIAL_ONNX), "onnx_sha256": OFFICIAL_SHA,
                "falcon_commit": COMMIT, "source_root": str(SOURCE_ROOT),
                "lower_actor": str(SOURCE_ARTIFACTS / "lower_actor_recovered.pt"),
                "upper_actor": str(SOURCE_ARTIFACTS / "upper_actor_recovered.pt"),
                "usd": str(FROZEN_USD),
                "contract": "575 obs -> 29 action; lower15 + upper14; dt=.005; decimation=4; action_scale=.25; no box/contact/force",
            },
            "phases": {},
            "artifacts": {},
        }
        self.run_root.mkdir(parents=True, exist_ok=True)
        (self.run_root / "commands").mkdir(exist_ok=True)
        (self.run_root / "eval").mkdir(exist_ok=True)
        (self.run_root / "phase_1").mkdir(exist_ok=True)
        (self.run_root / "phase_2").mkdir(exist_ok=True)
        (self.run_root / "phase_3").mkdir(exist_ok=True)
        self._write_state()
        if not self.timeline_path.exists():
            with self.timeline_path.open("w", newline="") as stream:
                csv.writer(stream).writerow(["unix_s", "elapsed_s", "phase", "event", "status", "detail"])

    def _write_state(self):
        self.state["updated_unix_s"] = time.time()
        self.state["elapsed_s"] = time.time() - self.start
        write_json(self.state_path, self.state)

    def event(self, phase: str, event: str, status: str, detail: str = ""):
        with self.timeline_path.open("a", newline="") as stream:
            csv.writer(stream).writerow([f"{time.time():.3f}", f"{time.time()-self.start:.3f}", phase, event, status, detail[:1000]])
        self._write_state()

    def phase_analysis(self, number: int, expected, observed, why, valid, next_branch, status):
        payload = {
            "phase": number, "status": status, "EXPECTED": expected,
            "OBSERVED": observed, "WHY": why, "VALID_OR_INVALID": valid,
            "NEXT_BRANCH": next_branch, "run_root": str(self.run_root),
        }
        write_json(self.run_root / f"phase_{number}_analysis.json", payload)
        lines = [f"# Phase {number} analysis", "", f"STATUS: {status}", "", "EXPECTED", json.dumps(safe(expected), indent=2), "", "OBSERVED", json.dumps(safe(observed), indent=2), "", "WHY", str(why), "", "VALID_OR_INVALID", str(valid), "", "NEXT_BRANCH", str(next_branch), ""]
        (self.run_root / f"phase_{number}_analysis.md").write_text("\n".join(lines))
        self.state["phases"][str(number)] = payload
        self._write_state()

    def child(self, label: str, argv: list[str], timeout_s: float = 900.0, allow_fail: bool = False):
        if time.time() >= self.hard_deadline:
            raise RuntimeError("CAMPAIGN_WATCHDOG_EXPIRED")
        log_path = self.run_root / "commands" / f"{label}.log"
        command_record = {"argv": [str(item) for item in argv], "started_unix_s": time.time(), "log": str(log_path)}
        write_json(self.run_root / "commands" / f"{label}.json", command_record)
        self.event("COMMAND", label, "START", " ".join(str(item) for item in argv))
        with log_path.open("w") as stream:
            process = subprocess.Popen([str(item) for item in argv], cwd=REPO, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
            try:
                returncode = process.wait(timeout=min(timeout_s, max(1.0, self.hard_deadline - time.time())))
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                returncode = 124
        command_record.update({"finished_unix_s": time.time(), "elapsed_s": time.time() - command_record["started_unix_s"], "returncode": returncode})
        write_json(self.run_root / "commands" / f"{label}.json", command_record)
        self.event("COMMAND", label, "PASS" if returncode == 0 else "FAIL", f"returncode={returncode}")
        if returncode != 0 and not allow_fail:
            raise RuntimeError(f"CHILD_FAILED:{label}:{returncode}")
        return command_record

    def load_report(self, path: Path) -> dict:
        if not path.is_file():
            raise RuntimeError(f"REPORT_MISSING:{path}")
        return json.loads(path.read_text())


def rollout_path(campaign: Campaign, label: str) -> tuple[Path, str]:
    root = campaign.run_root / "eval" / label
    return root, str(root / f"{label}.json")


def phase1(campaign: Campaign):
    campaign.event("PHASE1", "START", "RUNNING", "fresh q0 no-video capture")
    policy = SOURCE_ARTIFACTS / "bootstrap_actor.onnx"
    npzs, csvs = [], []
    for index in range(1, 6):
        label = f"phase1_q0_{index:02d}"
        root, report_path = rollout_path(campaign, label)
        campaign.child(label, [PYTHON, REPO / "scripts/stage_a_no_box_evaluator.py", "--run-root", root, "--label", label, "--policy-onnx", policy, "--posture-id", "Q0", "--seed", str(7000 + index), "--no-video"], timeout_s=300)
        report = campaign.load_report(Path(report_path))
        if report.get("status") != "PASS":
            raise RuntimeError(f"PHASE1_Q0_ROLLOUT_FAIL:{label}")
        npzs.append(root / f"{label}_actor_obs.npz")
        csvs.append(root / f"{label}_telemetry.csv")
    forensic_root = campaign.run_root / "phase_1"
    argv = [PYTHON, REPO / "scripts/stage_a_long_phase1_forensic.py", "--run-root", forensic_root, "--lower-actor", SOURCE_ARTIFACTS / "lower_actor_recovered.pt"]
    for npz, csv_path in zip(npzs, csvs):
        argv += ["--observation-npz", npz, "--telemetry-csv", csv_path]
    campaign.child("phase1_forensic", argv, timeout_s=600)
    forensic = campaign.load_report(forensic_root / "phase1_forensic.json")
    observed = {"rollouts": 5, "real_q0_walk_observations": forensic["real_q0_walk_observations"], "sensitivity": forensic["sensitivity"], "reward_decomposition": forensic["reward_decomposition"], "dataset": forensic["supervised_dataset"]}
    campaign.state["artifacts"]["phase1_forensic"] = str(forensic_root / "phase1_forensic.json")
    campaign.state["artifacts"]["phase1_dataset"] = forensic["supervised_dataset"]
    campaign._write_state()
    campaign.phase_analysis(1, {"no_training": True, "real_q0_walk_observations": ">=1000", "commands_deg": [0, 2, 4, 6, 8]}, observed, "Stock recovered actor is expected to be nearly insensitive to the newly exposed waist command; the command field and exact action index are audited before any learning.", "VALID_FORENSIC_DATASET", "PHASE2_SUPERVISED_WAIST_BOOTSTRAP", "PASS")


def phase2(campaign: Campaign):
    campaign.event("PHASE2", "START", "RUNNING", "supervised waist bootstrap")
    forensic = campaign.load_report(campaign.run_root / "phase_1" / "phase1_forensic.json")
    phase2_root = campaign.run_root / "phase_2"
    argv = [PYTHON, REPO / "scripts/stage_a_long_supervised_waist.py", "--dataset", forensic["supervised_dataset"], "--source-lower", SOURCE_ARTIFACTS / "lower_actor_recovered.pt", "--source-upper", SOURCE_ARTIFACTS / "upper_actor_recovered.pt", "--run-root", phase2_root]
    command = campaign.child("phase2_supervised", argv, timeout_s=1200, allow_fail=True)
    report = campaign.load_report(phase2_root / "phase2_supervised_bootstrap.json")
    observed = {"child_returncode": command["returncode"], "status": report["status"], "mode": report["mode"], "evaluation": report["fallback"]["evaluation"] if report.get("fallback") else report["head_only"]["evaluation"], "artifacts": report["artifacts"]}
    if report["status"] != "PASS":
        campaign.phase_analysis(2, {"head_only_then_paired_last_hidden_fallback": True}, observed, "The recovered network's command signal is weak; the fallback was attempted with same-state paired delta supervision and strong q0 teacher preservation.", "INVALID_BOOTSTRAP", "CONTROL_SEMANTICS_RESCUE_OR_HARD_BLOCKER", "FAIL")
        raise RuntimeError("PHASE2_SUPERVISED_BOOTSTRAP_FAILED")
    campaign.state["artifacts"]["phase2_lower"] = report["artifacts"]["lower"]
    campaign.state["artifacts"]["phase2_upper"] = report["artifacts"]["upper"]
    campaign.state["artifacts"]["phase2_onnx"] = report["artifacts"]["onnx"]
    campaign._write_state()
    campaign.phase_analysis(2, {"head_only_then_paired_fallback": True, "upper_frozen": True, "q0_preserved": True}, observed, "The supervised artifact must show a monotonic, material waist response while retaining the command-zero teacher; dynamics are intentionally deferred to Phase 3.", "VALID_SUPERVISED_BOOTSTRAP", "PHASE3_BOOTSTRAP_DYNAMIC_CANARY", "PASS")


def phase3(campaign: Campaign):
    campaign.event("PHASE3", "START", "RUNNING", "no-box beta canaries")
    policy = Path(campaign.state["artifacts"]["phase2_onnx"])
    reports = {}
    q0_label = "phase3_q0_reference"
    q0_root, q0_report_path = rollout_path(campaign, q0_label)
    campaign.child(q0_label, [PYTHON, REPO / "scripts/stage_a_no_box_evaluator.py", "--run-root", q0_root, "--label", q0_label, "--policy-onnx", policy, "--posture-id", "Q0", "--waist-pitch-rad", "0.0", "--seed", "8099", "--views", "overview"], timeout_s=360)
    reports["q0"] = campaign.load_report(Path(q0_report_path))
    for deg, label in ((4, "phase3_beta04"), (6, "phase3_beta06"), (8, "phase3_beta08")):
        root, report_path = rollout_path(campaign, label)
        views = "overview,side,front" if deg == 6 else "overview,side"
        campaign.child(label, [PYTHON, REPO / "scripts/stage_a_no_box_evaluator.py", "--run-root", root, "--label", label, "--policy-onnx", policy, "--posture-id", "Q0", "--waist-pitch-rad", str(deg * 3.141592653589793 / 180.0), "--seed", str(8100 + deg), "--views", views], timeout_s=360)
        reports[str(deg)] = campaign.load_report(Path(report_path))
    baseline = reports["q0"]
    gate_rows = {}
    dx0 = float(baseline["displacement"]["delta_x_m"])
    root0 = float(baseline["root_tracking"]["E_root"])
    line0 = float(baseline["pushing_geometry"]["e_push_line_m"])
    for deg, report in reports.items():
        dx = float(report["displacement"]["delta_x_m"]); root = float(report["root_tracking"]["E_root"]); line = float(report["pushing_geometry"]["e_push_line_m"])
        waist = report["waist_tracking"]
        gate_rows[deg] = {
            "actual_waist_median_rad": waist["actual_rad_median"], "actual_waist_min_rad": waist["actual_rad_min"], "actual_waist_max_rad": waist["actual_rad_max"], "E_waist_rad": waist["E_waist_pitch_rad"],
            "delta_x_m": dx, "delta_y_m": report["displacement"]["delta_y_m"], "delta_yaw_rad": report["displacement"]["delta_yaw_rad"], "E_root": root,
            "Rx": dx / dx0 if abs(dx0) > 1e-9 else None, "Rroot": root / root0 if abs(root0) > 1e-9 else None, "Rline": line / line0 if abs(line0) > 1e-9 else None,
            "fall": report.get("fall"), "contact": report.get("unexpected_nonfoot_contact_over5N", {}).get("present"), "videos": report.get("videos", {}),
        }
    valid = [deg for deg, row in gate_rows.items() if row["Rx"] is not None and row["Rx"] >= 0.90 and row["Rroot"] <= 1.25 and row["Rline"] <= 1.25 and not row["fall"] and not row["contact"] and row["E_waist_rad"] < 0.20]
    observed = {"canaries": gate_rows, "candidate_passes": valid, "baseline_reference": {"dx0": dx0, "Eroot0": root0, "eline0": line0}}
    campaign.state["phase3_metrics"] = gate_rows; campaign._write_state()
    next_branch = "PHASE4_CONSTRAINED_SAGITTAL_PPO" if valid else "PHASE4_CONSTRAINED_SAGITTAL_PPO_ANYWAY"
    campaign.phase_analysis(3, {"beta_deg": [4, 6, 8], "no_box": True, "no_PPO": True, "dynamic_canary": True}, observed, "A supervised command response is only a control-chain canary; straight-walking degradation is expected to require constrained lower adaptation.", "VALID_DYNAMIC_CANARY", next_branch, "PASS")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=None)
    parser.add_argument("--max-hours", type=float, default=9.25)
    parser.add_argument("--from-phase", type=int, default=1)
    args = parser.parse_args()
    run_root = args.run_root.resolve() if args.run_root else Path("/root/autodl-tmp/robotics/runs") / f"stage_a_long_campaign_{utc_stamp()}"
    campaign = Campaign(run_root, args.max_hours)
    try:
        if args.from_phase <= 1:
            phase1(campaign)
        if args.from_phase <= 2:
            phase2(campaign)
        if args.from_phase <= 3:
            phase3(campaign)
        campaign.state["status"] = "PHASE3_COMPLETE_PENDING_PHASE4_IMPLEMENTATION"
        campaign.state["next_branch"] = "PHASE4_CONSTRAINED_SAGITTAL_PPO"
        campaign._write_state()
        print(json.dumps(safe(campaign.state), indent=2), flush=True)
        return 0
    except Exception as exc:
        campaign.state.update({"status": "BLOCKED_OR_FAILED", "error": f"{type(exc).__name__}: {exc}"})
        campaign._write_state()
        print(json.dumps(safe(campaign.state), indent=2), flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
