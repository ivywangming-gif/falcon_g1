#!/usr/bin/env python3
"""Bounded Stage-A curriculum campaign supervisor.

The supervisor keeps each Isaac process isolated, starts from the recovered
official actors, and records every worker/export/evaluation command.  It is a
no-box campaign: no asset, force, contact task, IK, or ONNX mutation is
created here.
"""

from __future__ import annotations

import argparse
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
SOURCE_CAMPAIGN = Path(
    "/root/autodl-tmp/robotics/runs/"
    "stage_a_falcon_onnx_bootstrap_and_isaaclab_finetune_20260809_074657"
)
SOURCE_ARTIFACTS = SOURCE_CAMPAIGN / "artifacts"
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
POSTURE_SOURCE = Path(
    "/root/autodl-tmp/robotics/runs/stage_a0_final_pushing_posture_selection_20260809_063251/"
    "stage_a0_final_pushing_posture_selection.json"
)
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
WAIST_8_RAD = 0.13962634015954636


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def metric(payload: dict, *keys: str, default=None):
    value = payload
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def safe_ratio(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def relative(candidate: dict, baseline: dict) -> dict:
    dx = metric(candidate, "displacement", "delta_x_m")
    line = metric(candidate, "pushing_geometry", "e_push_line_m")
    return {
        "Rx": safe_ratio(dx, metric(baseline, "displacement", "delta_x_m")),
        "Rupper": safe_ratio(
            metric(candidate, "upper_tracking", "E_q_MAE_rad"),
            metric(baseline, "upper_tracking", "E_q_MAE_rad"),
        ),
        "Rroot": safe_ratio(
            metric(candidate, "root_tracking", "E_root"),
            metric(baseline, "root_tracking", "E_root"),
        ),
        "Rline": safe_ratio(line, metric(baseline, "pushing_geometry", "e_push_line_m")),
    }


def adaptation_gate(report: dict, baseline: dict, stage: str) -> dict:
    rel = relative(report, baseline)
    physical = metric(report, "physical_palm", "semantic_valid_existing_10deg_and_front", default=False)
    gate = {
        "no_fall": not bool(report.get("fall")),
        "no_unexpected_nonfoot_contact": not bool(metric(report, "unexpected_nonfoot_contact_over5N", "present", default=False)),
        "Rx_ge_0.90": rel["Rx"] is not None and rel["Rx"] >= 0.90,
        "Rroot_le_1.25": rel["Rroot"] is not None and rel["Rroot"] <= 1.25,
        "Rline_le_1.25": rel["Rline"] is not None and rel["Rline"] <= 1.25,
    }
    if stage == "A1":
        waist = metric(report, "waist_tracking", "E_waist_pitch_rad")
        gate["waist_MAE_le_0.035"] = waist is not None and waist <= 0.035
    else:
        ddrop = metric(report, "physical_palm", "Ddrop_m")
        upper = rel["Rupper"]
        gate.update({
            "Rupper_le_2.0": upper is not None and upper <= 2.0,
            "Ddrop_le_0.03m": ddrop is not None and ddrop <= 0.03,
            "physical_palm_semantics": bool(physical),
        })
    return {"relative": rel, "gate": gate, "pass": all(gate.values())}


class Supervisor:
    def __init__(self, args):
        self.args = args
        self.start = time.time()
        self.stop_training = self.start + 150.0 * 60.0
        self.deadline = self.start + 180.0 * 60.0
        self.root = args.run_root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.active: set[int] = set()
        self.records = {"workers": [], "exports": [], "evaluations": [], "events": []}
        self._write_watchdog()
        signal.signal(signal.SIGTERM, self._signal_stop)
        signal.signal(signal.SIGINT, self._signal_stop)

    def _signal_stop(self, signum, _frame):
        self.records["events"].append({"event": "supervisor_signal", "signal": int(signum), "time": time.time()})
        self._write_status("STOPPED_BY_SIGNAL")
        for pid in list(self.active):
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        raise SystemExit(128 + signum)

    def _write_watchdog(self):
        write_json(self.root / "watchdog.json", {
            "campaign": "STAGE_A_CURRICULUM_RETRAIN",
            "start_unix_s": self.start,
            "ppo_stop_unix_s": self.stop_training,
            "hard_stop_unix_s": self.deadline,
            "ppo_budget_s": 150.0 * 60.0,
            "total_budget_s": 180.0 * 60.0,
            "tmux_required": True,
        })

    def _write_status(self, status: str, **extra):
        payload = {"status": status, "elapsed_s": time.time() - self.start, **extra}
        write_json(self.root / "campaign_status.json", payload)

    def command(self, label: str, command: list[str], timeout_s: float, allow_nonzero: bool = False) -> int:
        if time.time() >= self.deadline:
            raise RuntimeError("CAMPAIGN_HARD_WATCHDOG_EXPIRED")
        command_dir = self.root / "commands"
        command_dir.mkdir(parents=True, exist_ok=True)
        log_path = command_dir / f"{label}.log"
        write_json(command_dir / f"{label}.json", {"label": label, "argv": command, "started_unix_s": time.time()})
        with log_path.open("w") as log:
            process = subprocess.Popen(
                command,
                cwd=str(REPO),
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            self.active.add(process.pid)
            started = time.time()
            while process.poll() is None:
                if time.time() - started > timeout_s or time.time() >= self.deadline:
                    try:
                        os.killpg(process.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    try:
                        process.wait(timeout=20)
                    except subprocess.TimeoutExpired:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                        process.wait(timeout=10)
                    raise RuntimeError(f"COMMAND_TIMEOUT:{label}")
                time.sleep(1.0)
            returncode = int(process.returncode)
            self.active.discard(process.pid)
        record = {"label": label, "argv": command, "returncode": returncode, "log": str(log_path), "elapsed_s": time.time() - started}
        self.records["events"].append(record)
        write_json(command_dir / f"{label}.json", record)
        if returncode != 0 and not allow_nonzero:
            raise RuntimeError(f"COMMAND_FAILED:{label}:rc={returncode}")
        return returncode

    def prepare(self):
        artifact_root = self.root / "artifacts"
        artifact_root.mkdir(parents=True, exist_ok=True)
        for name in ("lower_actor_recovered.pt", "upper_actor_recovered.pt", "actor_recovery_manifest.json", "bootstrap_actor.onnx"):
            source = SOURCE_ARTIFACTS / name
            if not source.is_file():
                raise RuntimeError(f"EXACT_RECOVERED_ARTIFACT_MISSING:{source}")
            shutil.copy2(source, artifact_root / name)
        write_json(self.root / "provenance.json", {
            "campaign": "STAGE_A_CURRICULUM_RETRAIN",
            "official_onnx": str(OFFICIAL_ONNX),
            "official_onnx_sha256": sha256(OFFICIAL_ONNX),
            "expected_official_onnx_sha256": OFFICIAL_SHA,
            "falcon_commit": "a967a6d8494f57777cf8d266a644ac8e45833301",
            "source_campaign": str(SOURCE_CAMPAIGN),
            "exact_recovered_artifacts": {
                name: {"path": str(SOURCE_ARTIFACTS / name), "sha256": sha256(SOURCE_ARTIFACTS / name)}
                for name in ("lower_actor_recovered.pt", "upper_actor_recovered.pt", "bootstrap_actor.onnx")
            },
            "posture_source": {"path": str(POSTURE_SOURCE), "sha256": sha256(POSTURE_SOURCE)},
            "frozen_usd": str(REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"),
            "contract": {"actor_obs": 575, "action": 29, "box": False, "contact": False, "force": False},
            "invalid_prior_adaptation": "INVALID_PENDING_TARGET_INJECTION_AUDIT",
        })
        self._write_status("PREPARED")

    def worker(self, label: str, mode: str, iterations: int, stage_mode: str, curriculum_start: int,
               actor_mode: str, resume: Path | None, lower_lr: float, upper_lr: float) -> Path:
        if time.time() >= self.stop_training:
            raise RuntimeError("PPO_STOP_DEADLINE_REACHED")
        command = [
            sys.executable, str(REPO / "scripts/stage_a_isaaclab_train_worker.py"),
            "--run-root", str(self.root), "--mode", mode, "--num-envs", str(self.args.num_envs),
            "--iterations", str(iterations), "--deadline-epoch", str(self.stop_training),
            "--campaign-start-epoch", str(self.start), "--label", label, "--seed", str(self.args.seed),
            "--anchor-total", "0.40", "--lower-actor-lr", str(lower_lr), "--upper-actor-lr", str(upper_lr),
            "--stage-mode", stage_mode, "--curriculum-iteration-start", str(curriculum_start),
            "--actor-update-mode", actor_mode, "--bootstrap-artifact-root", str(self.root / "artifacts"),
        ]
        if resume is not None:
            command += ["--resume", str(resume)]
        timeout_s = max(120.0, min(self.stop_training - time.time() + 60.0, 45.0 * 60.0))
        self._write_status("TRAINING", stage=stage_mode, label=label, curriculum_iteration=curriculum_start)
        self.command(label, command, timeout_s)
        result_path = self.root / "training" / label / "worker_result.json"
        if not result_path.is_file():
            raise RuntimeError(f"WORKER_RESULT_MISSING:{label}")
        result = json.loads(result_path.read_text())
        self.records["workers"].append(result)
        write_json(self.root / "campaign_records.json", self.records)
        if result.get("status") != "PASS":
            raise RuntimeError(f"WORKER_FAILED:{label}:{result.get('error')}")
        final = Path(result["final_checkpoint"]["checkpoint"])
        if not final.is_file():
            raise RuntimeError(f"WORKER_FINAL_CHECKPOINT_MISSING:{final}")
        return final

    def export(self, label: str, checkpoint: Path) -> Path:
        output = self.root / "artifacts" / "onnx" / f"{label}.onnx"
        report = self.root / "artifacts" / "onnx" / f"{label}_export.json"
        self._write_status("EXPORTING", label=label)
        self.command(
            f"export_{label}",
            [sys.executable, str(REPO / "scripts/stage_a_checkpoint_export.py"), "--checkpoint", str(checkpoint), "--output", str(output), "--report", str(report)],
            timeout_s=300.0,
        )
        self.records["exports"].append(json.loads(report.read_text()))
        write_json(self.root / "campaign_records.json", self.records)
        return output

    def evaluate(self, label: str, policy: Path, posture_id: str, waist_pitch_rad: float | None,
                 views: str = "side,overview") -> dict:
        eval_root = self.root / "eval" / label
        command = [
            sys.executable, str(REPO / "scripts/stage_a_no_box_evaluator.py"),
            "--run-root", str(eval_root), "--label", label, "--policy-onnx", str(policy),
            "--posture-id", posture_id, "--seed", str(self.args.seed), "--views", views,
        ]
        if waist_pitch_rad is not None:
            command += ["--waist-pitch-rad", str(waist_pitch_rad)]
        self._write_status("EVALUATING", label=label)
        self.command(f"eval_{label}", command, timeout_s=360.0, allow_nonzero=True)
        report_path = eval_root / f"{label}.json"
        if not report_path.is_file():
            raise RuntimeError(f"EVALUATION_REPORT_MISSING:{label}")
        report = json.loads(report_path.read_text())
        self.records["evaluations"].append(report)
        write_json(self.root / "campaign_records.json", self.records)
        return report

    def run(self) -> dict:
        self.prepare()
        # Fresh corrected-semantics critics are warmed with actors disabled.
        warmup = self.worker("critic_warmup", "warmup", 5, "A1", 0, "none", None, 5.0e-6, 1.0e-5)
        current = warmup

        q0_baseline_policy = self.root / "artifacts" / "bootstrap_actor.onnx"
        q0_baseline = self.evaluate("reference_q0", q0_baseline_policy, "Q0", None, "overview")

        a1_reports = []
        for target in (20, 40, 60, 80):
            current = self.worker(
                f"A1_iter{target:03d}", "train", 20, "A1", target - 20,
                "lower", current, 5.0e-6, 1.0e-5,
            )
            policy = self.export(f"A1_iter{target:03d}", current)
            report = self.evaluate(f"A1_iter{target:03d}_canary8deg", policy, "Q0", WAIST_8_RAD, "side,overview")
            judged = {
                "stage_iteration": target,
                "checkpoint": str(current),
                "policy_onnx": str(policy),
                "report": report,
                "judgement": adaptation_gate(report, q0_baseline, "A1"),
            }
            a1_reports.append(judged)
            write_json(self.root / "a1_progress.json", {"reports": a1_reports})
        a1_pass = bool(a1_reports[-1]["judgement"]["pass"])
        if not a1_pass:
            result = {"status": "A1_FAIL", "a1": a1_reports, "q0_baseline": q0_baseline}
            write_json(self.root / "final_result.json", result)
            self._write_status("A1_FAIL", result=result)
            return result

        a2_reports = []
        # Evaluate the A1 starting policy against the final target before A2 updates.
        start_policy = self.export("A2_iter000", current)
        start_report = self.evaluate("A2_iter000", start_policy, "Z074_BETA08", None, "side,overview")
        a2_reports.append({
            "stage_iteration": 0, "checkpoint": str(current), "policy_onnx": str(start_policy),
            "report": start_report, "judgement": adaptation_gate(start_report, q0_baseline, "A2"),
        })
        for target in (25, 50, 100, 150, 200):
            delta = target - (a2_reports[-1]["stage_iteration"] if a2_reports else 0)
            current = self.worker(
                f"A2_iter{target:03d}", "train", delta, "A2", target - delta,
                "both", current, 2.5e-6, 5.0e-6,
            )
            policy = self.export(f"A2_iter{target:03d}", current)
            report = self.evaluate(f"A2_iter{target:03d}", policy, "Z074_BETA08", None, "side,overview")
            a2_reports.append({
                "stage_iteration": target, "checkpoint": str(current), "policy_onnx": str(policy),
                "report": report, "judgement": adaptation_gate(report, q0_baseline, "A2"),
            })
            write_json(self.root / "a2_progress.json", {"reports": a2_reports})
            if a2_reports[-1]["judgement"]["pass"] and target >= 50:
                break

        best = next((item for item in reversed(a2_reports) if item["judgement"]["pass"]), None)
        final_candidate = best or a2_reports[-1]
        best_source_policy = Path(final_candidate["policy_onnx"])
        best_policy = self.root / "artifacts" / "onnx" / "A2_best.onnx"
        shutil.copy2(best_source_policy, best_policy)
        best_checkpoint = Path(final_candidate["checkpoint"])
        # The best/final q0 retention is always a fresh deployment rollout.
        retention = self.evaluate("best_q0_retention", best_policy, "Q0", None, "side,overview")
        retention_judgement = {
            "Retain_forward": safe_ratio(metric(retention, "displacement", "delta_x_m"), metric(q0_baseline, "displacement", "delta_x_m")),
            "Retain_root": safe_ratio(metric(retention, "root_tracking", "E_root"), metric(q0_baseline, "root_tracking", "E_root")),
            "Retain_line": safe_ratio(metric(retention, "pushing_geometry", "e_push_line_m"), metric(q0_baseline, "pushing_geometry", "e_push_line_m")),
            "no_fall": not bool(retention.get("fall")),
            "no_unexpected_nonfoot_contact": not bool(metric(retention, "unexpected_nonfoot_contact_over5N", "present", default=False)),
        }
        retention_judgement["pass"] = bool(
            retention_judgement["Retain_forward"] is not None and retention_judgement["Retain_forward"] >= 0.95
            and retention_judgement["Retain_root"] is not None and retention_judgement["Retain_root"] <= 1.15
            and retention_judgement["Retain_line"] is not None and retention_judgement["Retain_line"] <= 1.25
            and retention_judgement["no_fall"] and retention_judgement["no_unexpected_nonfoot_contact"]
        )
        status = "PASS" if best is not None and retention_judgement["pass"] else ("FAIL_FORGETTING" if best is not None else "FAIL_UPPER_WORKSPACE_ADAPTATION")
        result = {
            "run_root": str(self.root), "q0_baseline": q0_baseline,
            "a1": a1_reports, "a2": a2_reports,
            "best": {"stage_iteration": final_candidate["stage_iteration"], "report": final_candidate["report"], "judgement": final_candidate["judgement"]},
            "best_policy_onnx": str(best_policy), "best_checkpoint": str(best_checkpoint),
            "q0_retention": {"report": retention, "judgement": retention_judgement},
            "status": status, "training_wall_clock_s": time.time() - self.start,
        }
        write_json(self.root / "final_result.json", result)
        self._write_status(status, result=result)
        return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=35)
    args = parser.parse_args()
    supervisor = Supervisor(args)
    try:
        result = supervisor.run()
    except Exception as exc:
        result = {"status": "BLOCKED_TRAINING_STACK", "error": f"{type(exc).__name__}: {exc}"}
        write_json(supervisor.root / "final_result.json", result)
        supervisor._write_status(result["status"], result=result)
        print(json.dumps(result, indent=2), flush=True)
        return 1
    print(json.dumps(result, indent=2), flush=True)
    return 0 if result.get("status") in {"PASS", "A1_FAIL", "FAIL_UPPER_WORKSPACE_ADAPTATION", "FAIL_FORGETTING"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
