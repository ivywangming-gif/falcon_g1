#!/usr/bin/env python3
"""CP1.14ZJ unified family-checkpoint loader canary.

This campaign never trains.  It validates one existing raw adapter checkpoint
and only then launches one isolated stand evaluation.
"""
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

import sys
sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
import cp1_13r_bootstrap as _compat  # noqa: F401,E402
from cp1_14zh_stage_guard import run_stage_guard
from falcon_g1.cp1_14zg_lifecycle import durable_atomic_json
from falcon_g1.cp1_14z_loader import inspect_family_checkpoint


class Campaign:
    def __init__(self, root: Path, channel: str, checkpoint: Path):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.channel = channel
        self.checkpoint = checkpoint.resolve()
        self.signaled = False

    def env(self):
        value = os.environ.copy()
        value["PYTHONPATH"] = f"{REPO}/scripts:{REPO}/src:{FALCON}"
        return value

    def status(self, stage: str, state: str, detail: str = "", **extra):
        durable_atomic_json(self.root / "status.json", {
            "stage": stage,
            "status": state,
            "detail": detail,
            "video_started": False,
            "training_started": False,
            "critic_training_started": False,
            "adapter_training_started": False,
            "formal_training_started": False,
            "updated_at": time.time(),
            **extra,
        })

    def signal_startup(self):
        if not self.signaled:
            subprocess.run(["tmux", "wait-for", "-S", self.channel], shell=False, check=True)
            self.signaled = True

    def callback(self, stage: str):
        def update(event, pid, compute, cleanup):
            self.status(stage, "RUNNING" if event != "CLEANUP_COMMITTED" else "STAGE_COMPLETE", event, worker_pid=pid, compute_complete=compute, cleanup_complete=cleanup)
            self.signal_startup()
        return update

    def validate(self):
        stage = self.root / "adapter_validation"
        stage.mkdir(parents=True, exist_ok=True)
        output = stage / "checkpoint_manifest.json"
        compute = self.root / "source_adapter_compute_result.json"
        # The source compute record is copied into this run as an immutable
        # audit input; it is never used as a training runtime object.
        source_compute = self.checkpoint.parent / "compute_result.json"
        if source_compute.is_file():
            compute.write_bytes(source_compute.read_bytes())
        else:
            raise FileNotFoundError(f"raw checkpoint compute result missing: {source_compute}")
        proc = subprocess.run([
            str(PYTHON), str(REPO / "scripts/cp1_14zi_adapter_validator.py"),
            "--checkpoint", str(self.checkpoint), "--compute-result", str(compute),
            "--output", str(output),
        ], shell=False, check=False, env=self.env(), capture_output=True, text=True, timeout=180)
        result = {
            "return_code": proc.returncode,
            "stdout": proc.stdout,
            "stderr": proc.stderr,
            "checkpoint": str(self.checkpoint),
            "manifest": str(output),
            "status": "PASS" if proc.returncode == 0 and output.is_file() else "FAIL",
        }
        durable_atomic_json(stage / "validator_process_result.json", result)
        if proc.returncode != 0 or not output.is_file():
            raise RuntimeError("CHECKPOINT_VALIDATOR_FAILED")
        manifest = json.loads(output.read_text())
        if manifest.get("status") != "PASS" or manifest.get("checkpoint_validated") is not True:
            raise RuntimeError("CHECKPOINT_MANIFEST_VALIDATION_FAILED")
        return manifest

    def evaluate(self):
        stage = self.root / "evaluation" / "stand"
        output = stage / "result.json"
        args = [
            PYTHON, REPO / "scripts/cp1_14zg_case_eval.py",
            "--policy", "student", "--case", "stand", "--output", output,
            "--num-envs", "1", "--duration", "2.0", "--steady-start", "1.0", "--seed", "35",
            "--pair-id", "zj_stand", "--checkpoint", self.checkpoint,
            "--family-adapter",
        ]
        result, compute, stage_result, cleanup = run_stage_guard(
            args, stage, 180, self.env(), self.callback("FAMILY_CHECKPOINT_EVALUATION"),
            self.root / "active_stage_guard.json",
        )
        evaluation = json.loads(output.read_text())
        if evaluation.get("status") != "PASS" or evaluation.get("result_complete") is not True:
            raise RuntimeError("FAMILY_EVALUATION_RESULT_FAILED")
        if evaluation.get("box_used") is not False or evaluation.get("force_enabled") is not False:
            raise RuntimeError("FAMILY_EVALUATION_SAFETY_ROUTE_FAILED")
        return evaluation, compute, stage_result, cleanup

    def run(self):
        try:
            self.status("ADAPTER_VALIDATION", "STARTING", "unified family checkpoint loader", checkpoint=str(self.checkpoint))
            if not self.checkpoint.is_file():
                raise FileNotFoundError(f"raw adapter checkpoint missing: {self.checkpoint}")
            interface = inspect_family_checkpoint(self.checkpoint)
            durable_atomic_json(self.root / "family_checkpoint_interface.json", interface)
            manifest = self.validate()
            durable_atomic_json(self.root / "checkpoint_manifest.json", manifest)
            self.status("ADAPTER_VALIDATION", "COMPLETED", "validator PASS; evaluation authorized", checkpoint_manifest=str(self.root / "adapter_validation/checkpoint_manifest.json"))
            self.signal_startup()
            evaluation, compute, stage_result, cleanup = self.evaluate()
            source_run = self.checkpoint.parents[2]
            source_lifecycle = source_run / "lifecycle_canary"
            warmup_manifest = json.loads((source_lifecycle / "critic_warmup/checkpoint_manifest.json").read_text())
            warmup_stage = json.loads((source_lifecycle / "critic_warmup/stage_result.json").read_text())
            warmup_cleanup = json.loads((source_lifecycle / "critic_warmup/cleanup_result.json").read_text())
            adapter_stage = json.loads((source_lifecycle / "adapter_001/stage_result.json").read_text())
            adapter_cleanup = json.loads((source_lifecycle / "adapter_001/cleanup_result.json").read_text())
            source_adapter_compute = json.loads((source_lifecycle / "adapter_001/compute_result.json").read_text())
            lifecycle_pass = (
                warmup_manifest.get("status") == "PASS"
                and warmup_stage.get("next_stage_authorized") is True
                and warmup_cleanup.get("cleanup_valid") is True
                and adapter_stage.get("next_stage_authorized") is True
                and adapter_cleanup.get("cleanup_valid") is True
                and source_adapter_compute.get("compute_complete") is True
                and stage_result.get("next_stage_authorized") is True
                and cleanup.get("cleanup_valid") is True
                and evaluation.get("result_complete") is True
                and evaluation.get("status") == "PASS"
            )
            durable_atomic_json(self.root / "lifecycle_canary_manifest.json", {
                "status": "PASS" if lifecycle_pass else "FAIL",
                "source_lifecycle_run": str(source_run),
                "raw_adapter_checkpoint_reused": True,
                "critic_warmup": {"manifest": warmup_manifest, "stage": warmup_stage, "cleanup": warmup_cleanup},
                "adapter_train": {"compute": source_adapter_compute, "stage": adapter_stage, "cleanup": adapter_cleanup},
                "adapter_validator": manifest,
                "stand_evaluation": {"result": evaluation, "compute": compute, "stage": stage_result, "cleanup": cleanup},
                "evaluation_started": True,
                "formal_training_started": False,
            })
            durable_atomic_json(self.root / "loader_canary_manifest.json", {
                "status": "PASS" if lifecycle_pass else "FAIL",
                "raw_adapter_checkpoint_reused": True,
                "validator": manifest,
                "evaluation": evaluation,
                "compute": compute,
                "stage_result": stage_result,
                "cleanup": cleanup,
                "evaluation_started": True,
                "formal_training_started": False,
            })
            if not lifecycle_pass:
                raise RuntimeError("LIFECYCLE_CANARY_COMBINATION_FAILED")
            self.status("FAMILY_CHECKPOINT_LOAD_CANARY_COMPLETE", "COMPLETED", "validator and stand evaluation PASS")
        except BaseException as exc:
            durable_atomic_json(self.root / "failure.json", {
                "status": "BLOCKED",
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "evaluation_started": (self.root / "evaluation").exists(),
                "formal_training_started": False,
            })
            self.status("FAILED", "BLOCKED", str(exc), evaluation_started=(self.root / "evaluation").exists())
            self.signal_startup()
            raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--startup-channel", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args()
    Campaign(args.run_root, args.startup_channel, args.checkpoint).run()


if __name__ == "__main__":
    main()
