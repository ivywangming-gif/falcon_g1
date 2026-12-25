#!/usr/bin/env python3
"""CP1.14ZL: validate adapter_005, then run five paired V2 evaluations."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
CHECKPOINT = REPO / "runs/cp1_14zh_lifecycle_20260804_091256/adapter_005/model_5.pt"
CASES = ("stand", "vx_pos_0.1", "vx_neg_0.1", "yaw_pos_0.1", "yaw_neg_0.1")

import sys
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
import cp1_13r_bootstrap  # noqa: F401,E402
from cp1_14zh_stage_guard import run_stage_guard
from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json
from falcon_g1.cp1_14z_loader import inspect_family_checkpoint


def _vector_delta(lhs, rhs):
    if isinstance(lhs, list) and isinstance(rhs, list):
        if len(lhs) != len(rhs):
            return None
        return [_vector_delta(a, b) for a, b in zip(lhs, rhs)]
    if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)):
        return float(lhs) - float(rhs)
    return None


def summarize(result: dict) -> dict:
    return {
        "status": result.get("status"),
        "result_complete": result.get("result_complete"),
        "duration_s": result.get("duration_s"),
        "steady_start_s": result.get("steady_start_s"),
        "control_dt": result.get("control_dt"),
        "steady_steps": result.get("steady_steps"),
        "actual_mean_per_env": result.get("actual_mean_per_env"),
        "command_error_rmse_per_env": result.get("command_error_rmse_per_env"),
        "command_axis": result.get("command_axis"),
        "command_axis_mean_per_env": result.get("command_axis_mean_per_env"),
        "command_axis_utilization_per_env": result.get("command_axis_utilization_per_env"),
        "wrong_sign_fraction_per_env": result.get("wrong_sign_fraction_per_env"),
        "translation_drift_per_env": result.get("translation_drift_per_env"),
        "yaw_drift_abs_per_env": result.get("yaw_drift_abs_per_env"),
        "integrated_error_per_env": result.get("integrated_error_per_env"),
        "termination_events": result.get("termination_events"),
        "timeout_terminations": result.get("timeout_terminations"),
        "non_timeout_termination_events": (result.get("termination_events", 0) - result.get("timeout_terminations", 0)),
        "root_height_terminations": result.get("root_height_terminations"),
        "orientation_terminations": result.get("orientation_terminations"),
        "illegal_contact_terminations": result.get("illegal_contact_terminations"),
        "lower_action_delta_p99": result.get("lower_action_delta_p99"),
        "lower_action_delta_max": result.get("lower_action_delta_max"),
        "upper_action_delta_max": result.get("upper_action_delta_max"),
        "box_used": result.get("box_used"),
        "force_enabled": result.get("force_enabled"),
        "evaluated_checkpoint_sha256": result.get("evaluated_checkpoint_sha256"),
        "checkpoint_loader_report": result.get("checkpoint_loader_report"),
    }


class EvaluationCampaign:
    def __init__(self, root: Path, startup_channel: str):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.startup_channel = startup_channel
        self.startup_signaled = False

    def env(self):
        value = os.environ.copy()
        value["PYTHONPATH"] = f"{REPO}/scripts:{REPO}/src:{FALCON}"
        return value

    def status(self, stage: str, state: str, detail: str = "", **extra):
        durable_atomic_json(self.root / "status.json", {
            "stage": stage, "status": state, "detail": detail,
            "training_started": False, "critic_training_started": False,
            "adapter_training_started": False, "formal_training_started": False,
            "video_started": False, "updated_at": time.time(), **extra,
        })

    def signal_startup(self):
        if not self.startup_signaled:
            subprocess.run(["tmux", "wait-for", "-S", self.startup_channel], check=True, shell=False)
            self.startup_signaled = True

    def callback(self, stage: str):
        def update(event, pid, compute, cleanup):
            self.status(stage, "RUNNING" if event != "CLEANUP_COMMITTED" else "STAGE_COMPLETE", event,
                        worker_pid=pid, compute_complete=compute, cleanup_complete=cleanup)
            self.signal_startup()
        return update

    def validate_checkpoint(self) -> dict:
        if not CHECKPOINT.is_file():
            raise FileNotFoundError(str(CHECKPOINT))
        interface = inspect_family_checkpoint(CHECKPOINT)
        durable_atomic_json(self.root / "family_checkpoint_interface.json", interface)
        stage = self.root / "adapter_validation"
        stage.mkdir(parents=True, exist_ok=True)
        compute = stage / "compute_result.json"
        compute.write_bytes((CHECKPOINT.parent / "compute_result.json").read_bytes())
        output = stage / "checkpoint_manifest.json"
        proc = subprocess.run([
            str(PYTHON), str(REPO / "scripts/cp1_14zi_adapter_validator.py"),
            "--checkpoint", str(CHECKPOINT), "--compute-result", str(compute),
            "--output", str(output), "--expected-update", "5", "--adapter-change-policy", "all",
        ], check=False, shell=False, env=self.env(), capture_output=True, text=True, timeout=300)
        durable_atomic_json(stage / "validator_process_result.json", {
            "return_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr,
            "status": "PASS" if proc.returncode == 0 and output.is_file() else "FAIL",
        })
        if proc.returncode != 0 or not output.is_file():
            raise RuntimeError("CHECKPOINT_VALIDATOR_FAILED")
        report = json.loads(output.read_text())
        if report.get("status") != "PASS" or report.get("checkpoint_validated") is not True:
            raise RuntimeError("CHECKPOINT_MANIFEST_VALIDATION_FAILED")
        durable_atomic_json(self.root / "checkpoint_manifest.json", report)
        return report

    def evaluate_one(self, policy: str, case: str):
        stage = self.root / "evaluation" / policy / case
        output = stage / "result.json"
        argv = [
            str(PYTHON), str(REPO / "scripts/cp1_14zg_case_eval.py"),
            "--policy", policy, "--case", case, "--output", str(output),
            "--num-envs", "4", "--duration", "10.0", "--steady-start", "1.0",
            "--seed", "35", "--pair-id", f"zl_{policy}_{case}",
        ]
        if policy == "student":
            argv += ["--checkpoint", str(CHECKPOINT), "--family-adapter"]
        stage_result, compute, cleanup = run_stage_guard(
            argv, stage, 1200, self.env(), self.callback(f"EVALUATION_{policy}_{case}"),
            self.root / "active_stage_guard.json",
        )
        if not stage_result.get("next_stage_authorized") or not cleanup.get("cleanup_valid"):
            raise RuntimeError(f"EVALUATION_CLEANUP_FAILED:{policy}:{case}")
        result = json.loads(output.read_text())
        if result.get("status") != "PASS" or result.get("result_complete") is not True:
            raise RuntimeError(f"EVALUATION_RESULT_FAILED:{policy}:{case}")
        if result.get("box_used") is not False or result.get("force_enabled") is not False:
            raise RuntimeError(f"EVALUATION_SAFETY_ROUTE_FAILED:{policy}:{case}")
        return result, compute, stage_result, cleanup

    def run(self):
        self.status("ADAPTER_VALIDATION", "STARTING", "generic all-adapter validator", checkpoint=str(CHECKPOINT))
        manifest = self.validate_checkpoint()
        self.status("ADAPTER_VALIDATION", "COMPLETED", "PASS; evaluations authorized")
        self.signal_startup()
        comparisons = {}
        for case in CASES:
            self.status(f"EVALUATION_{case}", "STARTING", "paired teacher/student V2 metrics")
            student = self.evaluate_one("student", case)
            teacher = self.evaluate_one("teacher", case)
            student_summary = summarize(student[0])
            teacher_summary = summarize(teacher[0])
            comparisons[case] = {
                "student": student_summary,
                "teacher": teacher_summary,
                "student_minus_teacher": {
                    "actual_mean_per_env": _vector_delta(student_summary["actual_mean_per_env"], teacher_summary["actual_mean_per_env"]),
                    "command_error_rmse_per_env": _vector_delta(student_summary["command_error_rmse_per_env"], teacher_summary["command_error_rmse_per_env"]),
                    "translation_drift_per_env": _vector_delta(student_summary["translation_drift_per_env"], teacher_summary["translation_drift_per_env"]),
                    "yaw_drift_abs_per_env": _vector_delta(student_summary["yaw_drift_abs_per_env"], teacher_summary["yaw_drift_abs_per_env"]),
                    "non_timeout_termination_events": student_summary["non_timeout_termination_events"] - teacher_summary["non_timeout_termination_events"],
                    "lower_action_delta_p99": student_summary["lower_action_delta_p99"] - teacher_summary["lower_action_delta_p99"],
                },
                "student_artifacts": {"result": str(self.root / "evaluation/student" / case / "result.json"), "compute": student[1], "stage": student[2], "cleanup": student[3]},
                "teacher_artifacts": {"result": str(self.root / "evaluation/teacher" / case / "result.json"), "compute": teacher[1], "stage": teacher[2], "cleanup": teacher[3]},
            }
            durable_atomic_json(self.root / "case_comparisons.json", comparisons)
            self.status(f"EVALUATION_{case}", "COMPLETED", "student and teacher PASS")
        durable_atomic_json(self.root / "evaluation_manifest.json", {
            "status": "PASS", "checkpoint_manifest": manifest,
            "checkpoint": str(CHECKPOINT), "checkpoint_sha256": manifest["checkpoint_sha256"],
            "cases": list(CASES), "num_envs": 4, "duration_s": 10.0, "steady_start_s": 1.0,
            "metric_semantics": "CP1.14X_PER_ENV_METRICS_V2", "box_used": False,
            "force_enabled": False, "comparisons": comparisons, "adapter10_started": False,
        })
        self.status("EVALUATION_COMPLETE", "COMPLETED", "stopped before adapter10", case_count=len(CASES))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--startup-channel", required=True)
    args = parser.parse_args()
    campaign = EvaluationCampaign(args.run_root, args.startup_channel)
    try:
        campaign.run()
        return 0
    except BaseException as exc:
        durable_atomic_json(campaign.root / "failure.json", {
            "status": "BLOCKED", "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(), "adapter10_started": False,
        })
        campaign.status("FAILED", "BLOCKED", str(exc), adapter10_started=False)
        if not campaign.startup_signaled:
            subprocess.run(["tmux", "wait-for", "-S", campaign.startup_channel], check=False, shell=False)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
