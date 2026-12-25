#!/usr/bin/env python3
"""Bounded CP1.14 run: warmup five, adapter five, and five isolated cases."""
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
CASES = ("stand", "vx_pos_0.1", "vx_neg_0.1", "yaw_pos_0.1", "yaw_neg_0.1")

import sys
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
import cp1_13r_bootstrap  # noqa: F401,E402
from cp1_14zh_stage_guard import run_stage_guard
from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json


class BoundedCampaign:
    def __init__(self, root: Path, startup_channel: str):
        self.root = root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.startup_channel = startup_channel
        self.startup_signaled = False
        self.flags = {
            "training_started": False,
            "critic_training_started": False,
            "adapter_training_started": False,
            "formal_training_started": False,
            "video_started": False,
        }

    def env(self) -> dict[str, str]:
        value = os.environ.copy()
        value["PYTHONPATH"] = f"{REPO}/scripts:{REPO}/src:{FALCON}"
        return value

    def status(self, stage: str, state: str, detail: str = "", **extra) -> None:
        durable_atomic_json(self.root / "status.json", {
            "stage": stage,
            "status": state,
            "detail": detail,
            "updated_at": time.time(),
            **self.flags,
            **extra,
        })

    def callback(self, stage: str, kind: str):
        def update(event, pid, compute, cleanup):
            if event == "PROCESS_STARTED":
                if kind == "critic":
                    self.flags.update(training_started=True, critic_training_started=True)
                elif kind == "adapter":
                    self.flags.update(training_started=True, adapter_training_started=True)
            self.status(stage, "RUNNING" if event != "CLEANUP_COMMITTED" else "STAGE_COMPLETE", event,
                        worker_pid=pid, compute_complete=compute, cleanup_complete=cleanup)
            if event == "PROCESS_STARTED" and not self.startup_signaled:
                subprocess.run(["tmux", "wait-for", "-S", self.startup_channel], check=True, shell=False)
                self.startup_signaled = True
        return update

    def guard(self, argv, stage_dir: Path, stage: str, kind: str, timeout: int = 3600):
        return run_stage_guard(
            argv, stage_dir, timeout, self.env(),
            self.callback(stage, kind), self.root / "active_stage_guard.json",
        )

    @staticmethod
    def require_stage(stage_result: dict, cleanup: dict) -> None:
        if not stage_result.get("next_stage_authorized"):
            raise RuntimeError("STAGE_RESULT_NOT_AUTHORIZED")
        if not cleanup.get("cleanup_valid") or cleanup.get("orphan_count") != 0:
            raise RuntimeError("STAGE_CLEANUP_CONTRACT_FAILED")

    def validate_warmup(self, stage_dir: Path, checkpoint: Path) -> dict:
        output = stage_dir / "checkpoint_manifest.json"
        proc = subprocess.run([
            str(PYTHON), str(REPO / "scripts/cp1_14zi_checkpoint_validator.py"),
            "--checkpoint", str(checkpoint),
            "--compute-result", str(stage_dir / "compute_result.json"),
            "--output", str(output), "--expected-update", "5",
        ], check=False, shell=False, env=self.env(), capture_output=True, text=True, timeout=300)
        durable_atomic_json(stage_dir / "validator_process_result.json", {
            "return_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr,
            "status": "PASS" if proc.returncode == 0 and output.is_file() else "FAIL",
        })
        if proc.returncode != 0 or not output.is_file():
            raise RuntimeError("CHECKPOINT_MANIFEST_VALIDATION_FAILED")
        report = json.loads(output.read_text())
        if report.get("status") != "PASS" or report.get("checkpoint_validated") is not True:
            raise RuntimeError("CHECKPOINT_MANIFEST_VALIDATION_FAILED")
        return report

    def validate_adapter(self, stage_dir: Path, checkpoint: Path) -> dict:
        output = stage_dir / "checkpoint_manifest.json"
        proc = subprocess.run([
            str(PYTHON), str(REPO / "scripts/cp1_14zi_adapter_validator.py"),
            "--checkpoint", str(checkpoint),
            "--compute-result", str(stage_dir / "compute_result.json"),
            "--output", str(output), "--expected-update", "5",
        ], check=False, shell=False, env=self.env(), capture_output=True, text=True, timeout=300)
        durable_atomic_json(stage_dir / "validator_process_result.json", {
            "return_code": proc.returncode, "stdout": proc.stdout, "stderr": proc.stderr,
            "status": "PASS" if proc.returncode == 0 and output.is_file() else "FAIL",
        })
        if proc.returncode != 0 or not output.is_file():
            raise RuntimeError("CHECKPOINT_MANIFEST_VALIDATION_FAILED")
        report = json.loads(output.read_text())
        if report.get("status") != "PASS" or report.get("checkpoint_validated") is not True:
            raise RuntimeError("CHECKPOINT_MANIFEST_VALIDATION_FAILED")
        return report

    def train(self, stage: str, mode: str, resume: Path | None = None, manifest: Path | None = None):
        stage_dir = self.root / stage
        argv = [
            str(PYTHON), str(REPO / "scripts/cp1_14zg_train_worker.py"),
            "--run-root", str(self.root), "--stage", stage,
            "--num-envs", "8", "--mode", mode,
        ]
        if resume is not None:
            argv += ["--resume", str(resume), "--resume-manifest", str(manifest)]
        stage_result, compute, cleanup = self.guard(argv, stage_dir, stage.upper(), "critic" if mode == "warmup" else "adapter")
        self.require_stage(stage_result, cleanup)
        checkpoint = Path(compute["checkpoint"]).resolve()
        if not checkpoint.is_file() or compute.get("updates_completed") != 5 or compute.get("learn_call_count") != 1:
            raise RuntimeError("TRAINING_COMPUTE_CONTRACT_FAILED")
        return checkpoint, compute, stage_result, cleanup

    def evaluate(self, checkpoint: Path, case: str):
        stage_dir = self.root / "evaluation" / case
        output = stage_dir / "result.json"
        argv = [
            str(PYTHON), str(REPO / "scripts/cp1_14zg_case_eval.py"),
            "--policy", "student", "--case", case, "--output", str(output),
            "--num-envs", "1", "--duration", "10.0", "--steady-start", "1.0",
            "--seed", "35", "--pair-id", f"zk_{case}", "--checkpoint", str(checkpoint),
            "--family-adapter",
        ]
        stage_result, compute, cleanup = self.guard(argv, stage_dir, f"EVALUATION_{case}", "evaluation", timeout=900)
        self.require_stage(stage_result, cleanup)
        if not output.is_file():
            raise RuntimeError(f"EVALUATION_ARTIFACT_MISSING:{case}")
        result = json.loads(output.read_text())
        if result.get("status") != "PASS" or result.get("result_complete") is not True:
            raise RuntimeError(f"EVALUATION_FAILED:{case}")
        if result.get("box_used") is not False or result.get("force_enabled") is not False:
            raise RuntimeError(f"EVALUATION_SAFETY_ROUTE_FAILED:{case}")
        return result, compute, stage_result, cleanup

    def run(self):
        self.status("CRITIC_WARMUP_5", "STARTING", "bounded five-update run")
        warmup, warm_compute, warm_stage, warm_cleanup = self.train("critic_warmup", "warmup")
        warm_manifest = self.validate_warmup(self.root / "critic_warmup", warmup)
        self.status("CRITIC_WARMUP_5", "COMPLETED", "independent validator PASS", checkpoint=str(warmup))

        self.status("ADAPTER_TRAIN_5", "STARTING", "resume from validated warmup checkpoint")
        adapter, adapter_compute, adapter_stage, adapter_cleanup = self.train(
            "adapter_005", "adapter", warmup, self.root / "critic_warmup/checkpoint_manifest.json",
        )
        adapter_manifest = self.validate_adapter(self.root / "adapter_005", adapter)
        self.status("ADAPTER_TRAIN_5", "COMPLETED", "independent unified validator PASS", checkpoint=str(adapter))

        cases = {}
        for case in CASES:
            self.status(f"EVALUATION_{case}", "STARTING", "10s canonical case")
            cases[case] = self.evaluate(adapter, case)
            self.status(f"EVALUATION_{case}", "COMPLETED", "PASS", result_complete=True)

        manifest = {
            "status": "PASS",
            "run_type": "CP1_14ZK_BOUNDED_5_UPDATE",
            "training_started": True,
            "formal_training_started": False,
            "policy_changed": False,
            "reward_changed": False,
            "lr_changed": False,
            "commands_changed": False,
            "box_used": False,
            "force_enabled": False,
            "critic_warmup": {"checkpoint": str(warmup), "compute": warm_compute, "stage": warm_stage, "cleanup": warm_cleanup, "manifest": warm_manifest},
            "adapter_train": {"checkpoint": str(adapter), "compute": adapter_compute, "stage": adapter_stage, "cleanup": adapter_cleanup, "manifest": adapter_manifest},
            "evaluations": {name: {"result": value[0], "compute": value[1], "stage": value[2], "cleanup": value[3]} for name, value in cases.items()},
            "case_count": len(cases),
            "case_names": list(cases),
        }
        durable_atomic_json(self.root / "bounded_training_manifest.json", manifest)
        self.status("BOUNDED_5_UPDATE_COMPLETE", "COMPLETED", "stopped after five cases", case_count=len(cases))


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--startup-channel", required=True)
    args = parser.parse_args()
    campaign = BoundedCampaign(args.run_root, args.startup_channel)
    try:
        campaign.run()
        return 0
    except BaseException as exc:
        durable_atomic_json(campaign.root / "failure.json", {
            "status": "BLOCKED", "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(), "formal_training_started": False,
        })
        campaign.status("FAILED", "BLOCKED", str(exc), formal_training_started=False)
        if not campaign.startup_signaled:
            subprocess.run(["tmux", "wait-for", "-S", campaign.startup_channel], check=False, shell=False)
            campaign.startup_signaled = True
        raise


if __name__ == "__main__":
    raise SystemExit(main())
