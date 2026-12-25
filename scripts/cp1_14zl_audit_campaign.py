#!/usr/bin/env python3
"""CP1.14ZL two-seed paired evaluation and no-step signal audit."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import time
import traceback
from pathlib import Path

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
CHECKPOINT = REPO / "runs/cp1_14zh_lifecycle_20260804_091256/adapter_005/model_5.pt"
CASES = ("stand", "vx_pos_0.1", "vx_neg_0.1", "yaw_pos_0.1", "yaw_neg_0.1")
SEEDS = (113, 211)
CANONICAL_ROOT = REPO / "runs/cp1_14zh_lifecycle_20260804_093549"

import sys
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
import cp1_13r_bootstrap  # noqa: F401,E402
from cp1_14zh_stage_guard import run_stage_guard
from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json
from falcon_g1.cp1_14z_loader import inspect_family_checkpoint


def env_for_child() -> dict:
    value = os.environ.copy()
    value["PYTHONPATH"] = f"{REPO}/scripts:{REPO}/src:{FALCON}"
    return value


def summary(result: dict) -> dict:
    keys = (
        "status", "result_complete", "seed", "policy", "case", "duration_s", "steady_start_s",
        "actual_mean_per_env", "command_error_rmse_per_env", "command_axis_utilization_per_env",
        "wrong_sign_fraction_per_env", "translation_drift_per_env", "yaw_drift_abs_per_env",
        "integrated_error_per_env", "termination_events", "timeout_terminations",
        "root_height_terminations", "orientation_terminations", "illegal_contact_terminations",
        "lower_action_delta_p99", "lower_action_delta_max", "upper_action_delta_max",
        "evaluated_checkpoint_sha256", "box_used", "force_enabled",
    )
    row = {key: result.get(key) for key in keys}
    row["non_timeout_termination_events"] = int(result.get("termination_events", 0)) - int(result.get("timeout_terminations", 0))
    return row


def delta(lhs, rhs):
    if isinstance(lhs, list) and isinstance(rhs, list):
        return [delta(left, right) for left, right in zip(lhs, rhs)]
    if isinstance(lhs, (int, float)) and isinstance(rhs, (int, float)):
        return float(lhs) - float(rhs)
    return None


class AuditCampaign:
    def __init__(self, root: Path, startup_channel: str):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.startup_channel = startup_channel
        self.startup_signaled = False

    def status(self, stage: str, state: str, detail: str = "", **extra):
        durable_atomic_json(self.root / "status.json", {
            "stage": stage, "status": state, "detail": detail,
            "training_started": False, "formal_training_started": False,
            "adapter_training_started": False, "optimizer_step_calls": 0,
            "updated_at": time.time(), **extra,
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

    def evaluate_one(self, policy: str, case: str, seed: int):
        stage = self.root / "evaluation" / f"seed_{seed}" / policy / case
        output = stage / "result.json"
        argv = [
            str(PYTHON), str(REPO / "scripts/cp1_14zg_case_eval.py"),
            "--policy", policy, "--case", case, "--output", str(output),
            "--num-envs", "4", "--duration", "10.0", "--steady-start", "1.0",
            "--seed", str(seed), "--pair-id", f"zl_seed{seed}_{policy}_{case}",
        ]
        if policy == "student":
            argv += ["--checkpoint", str(CHECKPOINT), "--family-adapter"]
        stage_result, compute, cleanup = run_stage_guard(
            argv, stage, 1200, env_for_child(), self.callback(f"EVAL_SEED_{seed}_{policy}_{case}"),
            self.root / "active_stage_guard.json",
        )
        result = json.loads(output.read_text())
        if not stage_result.get("next_stage_authorized") or not cleanup.get("cleanup_valid"):
            raise RuntimeError(f"EVALUATION_CLEANUP_FAILED:{seed}:{policy}:{case}")
        if result.get("status") != "PASS" or result.get("result_complete") is not True:
            raise RuntimeError(f"EVALUATION_RESULT_FAILED:{seed}:{policy}:{case}")
        if result.get("box_used") is not False or result.get("force_enabled") is not False:
            raise RuntimeError(f"EVALUATION_SAFETY_ROUTE_FAILED:{seed}:{policy}:{case}")
        return result, compute, stage_result, cleanup

    def read_existing_exposure(self) -> dict:
        metrics = CHECKPOINT.parent / "metrics.jsonl"
        rows = [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()]
        fields = ("assignment_count", "control_step_count", "steady_sample_count", "reset_count")
        present = {field: any(field in row or field in row.get("contract_evidence", {}) for row in rows) for field in fields}
        reset_path = CHECKPOINT.parent / "reset_contract.json"
        reset = json.loads(reset_path.read_text()) if reset_path.is_file() else {}
        return {
            "source_metrics": str(metrics), "row_count": len(rows),
            "requested_fields_present": present,
            "assignment_counts_available": present["assignment_count"],
            "control_step_counts_available": present["control_step_count"],
            "steady_samples_available": present["steady_sample_count"],
            "reset_count_available": present["reset_count"],
            "artifact_coverage_conclusion": "INSUFFICIENT_ARTIFACT_FIELDS; probe_required",
            "reset_contract_keys": sorted(reset) if isinstance(reset, dict) else [],
            "reset_contract": reset,
        }

    def run(self):
        if not CHECKPOINT.is_file():
            raise FileNotFoundError(str(CHECKPOINT))
        interface = inspect_family_checkpoint(CHECKPOINT)
        durable_atomic_json(self.root / "family_checkpoint_interface.json", interface)
        self.status("ROBUSTNESS", "STARTING", "two new frozen seeds")
        comparisons = {}
        for seed in SEEDS:
            for case in CASES:
                self.status(f"SEED_{seed}_{case}", "STARTING", "paired teacher/student")
                student = self.evaluate_one("student", case, seed)
                teacher = self.evaluate_one("teacher", case, seed)
                comparisons.setdefault(str(seed), {})[case] = {
                    "student": summary(student[0]), "teacher": summary(teacher[0]),
                    "student_minus_teacher": {
                        "actual_mean_per_env": delta(summary(student[0])["actual_mean_per_env"], summary(teacher[0])["actual_mean_per_env"]),
                        "command_error_rmse_per_env": delta(summary(student[0])["command_error_rmse_per_env"], summary(teacher[0])["command_error_rmse_per_env"]),
                        "command_axis_utilization_per_env": delta(summary(student[0])["command_axis_utilization_per_env"], summary(teacher[0])["command_axis_utilization_per_env"]),
                        "translation_drift_per_env": delta(summary(student[0])["translation_drift_per_env"], summary(teacher[0])["translation_drift_per_env"]),
                        "yaw_drift_abs_per_env": delta(summary(student[0])["yaw_drift_abs_per_env"], summary(teacher[0])["yaw_drift_abs_per_env"]),
                        "non_timeout_termination_events": summary(student[0])["non_timeout_termination_events"] - summary(teacher[0])["non_timeout_termination_events"],
                        "lower_action_delta_p99": summary(student[0])["lower_action_delta_p99"] - summary(teacher[0])["lower_action_delta_p99"],
                    },
                    "student_artifacts": {"result": str(self.root / "evaluation" / f"seed_{seed}" / "student" / case / "result.json"), "compute": student[1], "stage": student[2], "cleanup": student[3]},
                    "teacher_artifacts": {"result": str(self.root / "evaluation" / f"seed_{seed}" / "teacher" / case / "result.json"), "compute": teacher[1], "stage": teacher[2], "cleanup": teacher[3]},
                }
                durable_atomic_json(self.root / "case_comparisons.json", comparisons)
        self.status("ROBUSTNESS", "COMPLETED", "all paired seed cases PASS")

        exposure = self.read_existing_exposure()
        durable_atomic_json(self.root / "training_exposure_artifact_audit.json", exposure)
        probe_path = self.root / "signal_probe.json"
        self.status("SIGNAL_PROBE", "STARTING", "256 env, one rollout, no optimizer step")
        probe = subprocess.run([
            str(PYTHON), str(REPO / "scripts/cp1_14zl_signal_probe.py"),
            "--run-root", str(self.root), "--output", str(probe_path), "--num-envs", "256", "--steps", "128", "--seed", "35",
        ], shell=False, env=env_for_child(), timeout=1800, capture_output=True, text=True)
        durable_atomic_json(self.root / "signal_probe_process.json", {"return_code": probe.returncode, "stdout": probe.stdout[-12000:], "stderr": probe.stderr[-12000:]})
        if probe.returncode != 0 or not probe_path.is_file():
            raise RuntimeError("SIGNAL_PROBE_FAILED")
        probe_data = json.loads(probe_path.read_text())
        if probe_data.get("status") != "PASS" or probe_data.get("no_optimizer_step_pass") is not True:
            raise RuntimeError("SIGNAL_PROBE_CONTRACT_FAILED")
        self.status("SIGNAL_PROBE", "COMPLETED", "no optimizer step")

        canonical = {}
        canonical_path = CANONICAL_ROOT / "case_comparisons.json"
        if canonical_path.is_file():
            old = json.loads(canonical_path.read_text())
            canonical = old.get("comparisons", old)
        all_comparisons = {"35": canonical, **comparisons}
        durable_atomic_json(self.root / "all_seed_comparisons.json", all_comparisons)
        classification, reasons, recommendation = classify(all_comparisons, probe_data)
        final = {
            "schema": "CP1_14ZL_SIGN_ASYMMETRY_AND_TRAINING_SIGNAL_AUDIT_V1",
            "status": "PASS", "result_complete": True,
            "checkpoint": str(CHECKPOINT), "checkpoint_sha256": interface["checkpoint_sha256"],
            "canonical_seed": 35, "new_seeds": list(SEEDS),
            "paired_case_count": len(SEEDS) * len(CASES) * 2,
            "robustness": all_comparisons, "training_exposure_artifact_audit": exposure,
            "signal_probe": probe_data, "classification": classification,
            "classification_reasons": reasons, "unique_next_modification": recommendation,
            "adapter10_started": False, "training_started": False,
            "policy_changed": False, "reward_changed": False, "lr_changed": False,
            "commands_changed": False, "critic_changed": False, "ppo_changed": False,
            "onnx_changed": False,
        }
        durable_atomic_json(self.root / "sign_asymmetry_audit.json", final)
        durable_atomic_json(self.root / "audit_manifest.json", {
            "status": "PASS", "classification": classification, "classification_reasons": reasons,
            "recommendation": recommendation, "seed_count": 3, "case_count": 5,
            "probe": str(probe_path), "audit": str(self.root / "sign_asymmetry_audit.json"),
            "training_started": False, "adapter10_started": False,
        })
        self.status("AUDIT_COMPLETE", "COMPLETED", classification, classification=classification, adapter10_started=False)


def _positive_vx_degraded(row: dict) -> bool:
    student = row.get("student", {})
    teacher = row.get("teacher", {})
    su = student.get("command_axis_utilization_per_env") or []
    tu = teacher.get("command_axis_utilization_per_env") or []
    sr = student.get("command_error_rmse_per_env") or []
    tr = teacher.get("command_error_rmse_per_env") or []
    if not su or not tu or not sr or not tr:
        return False
    return float(sum(su) / len(su)) < float(sum(tu) / len(tu)) and float(sum(sr) / len(sr)) > float(sum(tr) / len(tr))


def classify(comparisons: dict, probe: dict):
    reasons = []
    vx_rows = []
    for seed, rows in comparisons.items():
        if "vx_pos_0.1" in rows:
            vx_rows.append((seed, _positive_vx_degraded(rows["vx_pos_0.1"])))
    vx_repeats = sum(flag for _, flag in vx_rows)
    reasons.append({"test": "vx_positive_degradation_repeats", "per_seed": vx_rows, "repeat_count": vx_repeats, "seed_sensitive": vx_repeats < 2})
    coverage = probe.get("coverage", {})
    fractions = [float(row.get("fraction", 0.0)) for row in coverage.values()]
    exposure_bad = bool(fractions) and max(fractions) - min(fractions) > 0.10 * 0.20
    reasons.append({"test": "command_exposure_imbalance_over_10_percent", "fractions": fractions, "triggered": exposure_bad})
    signal = probe.get("signal_by_command", {})
    adv = [float(signal[name]["advantage"]["std"] or 0.0) for name in ORDER if name in signal]
    value = [float(signal[name]["value_loss"]) for name in ORDER if name in signal]
    critic_bad = bool(adv and (max(adv) / max(min(x for x in adv if x > 0), 1.0e-12) > 2.0 or max(value) / max(min(x for x in value if x > 0), 1.0e-12) > 2.0))
    reasons.append({"test": "shared_critic_or_advantage_imbalance_over_2x", "advantage_std": adv, "value_loss": value, "triggered": critic_bad})
    cos = probe.get("gradient_conflict", {})
    conflict_bad = any(value is not None and value < -0.2 for value in cos.values())
    reasons.append({"test": "within_family_sign_gradient_conflict", "cosines": cos, "triggered": conflict_bad})
    # The probe exposes the primary/cross reward split; only classify a reward
    # ranking mismatch when the measured primary term is clearly weaker.
    reward_bad = False
    for name, row in signal.items():
        terms = row.get("reward_terms", {})
        primary = terms.get("cp1_13_precision_twist", {}).get("mean")
        cross = terms.get("cp1_13_cross_axis", {}).get("mean")
        if primary is not None and cross is not None and abs(float(primary)) < abs(float(cross)) * 0.5:
            reward_bad = True
    reasons.append({"test": "reward_gate_ranking_mismatch", "triggered": reward_bad})
    healthy = not exposure_bad and not critic_bad and not conflict_bad and not reward_bad
    bottleneck = healthy and vx_repeats >= 2
    reasons.append({"test": "representation_bottleneck", "coverage_reward_advantage_gradient_healthy": healthy, "triggered": bottleneck})
    if exposure_bad:
        return "COMMAND_EXPOSURE_IMBALANCE", reasons, "Fix the command sampler quota/steady exposure before any policy change."
    if critic_bad:
        return "SHARED_CRITIC_OR_ADVANTAGE_IMBALANCE", reasons, "Repair shared critic/advantage balancing only after a targeted signal test."
    if conflict_bad:
        return "WITHIN_FAMILY_SIGN_GRADIENT_CONFLICT", reasons, "Separate the conflicting sign gradients within the affected family adapter."
    if reward_bad:
        return "REWARD_GATE_RANKING_MISMATCH", reasons, "Re-rank the primary-axis reward gate after a bounded reward audit."
    if bottleneck:
        return "REPRESENTATION_BOTTLENECK", reasons, "Change only the command-conditioned representation after confirming the audit evidence."
    return "SEED_SENSITIVE_EVALUATION", reasons, "Repeat the fixed checkpoint evaluation with a larger frozen seed set; do not train yet."


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--startup-channel", required=True)
    args = parser.parse_args()
    campaign = AuditCampaign(args.run_root, args.startup_channel)
    try:
        campaign.run()
        return 0
    except BaseException as exc:
        durable_atomic_json(campaign.root / "failure.json", {"status": "FAIL", "error": f"{type(exc).__name__}: {exc}", "traceback": traceback.format_exc(), "training_started": False, "adapter10_started": False})
        campaign.status("FAILED", "FAIL", str(exc), adapter10_started=False)
        if not campaign.startup_signaled:
            subprocess.run(["tmux", "wait-for", "-S", campaign.startup_channel], check=False, shell=False)
        raise


if __name__ == "__main__":
    raise SystemExit(main())
