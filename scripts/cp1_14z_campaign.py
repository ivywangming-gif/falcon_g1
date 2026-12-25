#!/usr/bin/env python3
"""Serial CP1.14Z canary, adapter campaign, gates, and real-video coordinator."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

REPO = Path("/root/autodl-tmp/robotics/falcon-g1-access-push")
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
PARENT = REPO / "runs/cp1_14s_native_precision_logger_repaired_20260803_053843/formal/model_100.pt"
PARENT_SHA = "c7eb3c581bf750f1d23a6c55fb664c3f45af1518fa8b717a363a345435d687e5"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
TEACHER = REPO / "runs/cp1_14x_canonical_student_eval_20260803_095721/teacher"
TEACHER_MANIFEST = REPO / "runs/cp1_14x_canonical_student_eval_20260803_095721/teacher_manifest.json"
PAIRED_PROTOCOL = REPO / "runs/cp1_14x_canonical_student_eval_20260803_095721/paired_protocol.json"
PARENT_BASELINE = REPO / "runs/cp1_14y_bounded_300_autoscale_20260803_114228/model100_progress_baseline.json"
CASES = ("stand", "vx_pos_0.1", "vx_neg_0.1", "yaw_pos_0.1", "yaw_neg_0.1",
         "vx_pos_0.2", "vx_neg_0.2", "yaw_pos_0.2", "yaw_neg_0.2")
CORE = ("vx_pos_0.1", "vx_neg_0.1", "yaw_pos_0.1", "yaw_neg_0.1")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temp, path)


class Campaign:
    def __init__(self, root: Path, video_root: Path):
        self.root, self.video_root = root.resolve(), video_root.resolve()
        self.log_path = self.root / "campaign.log"
        self.metrics_path = self.root / "metrics.jsonl"
        self.started = time.time()
        self.training_started = False
        self.valid_gates: list[tuple[int, Path]] = []
        self.best_checkpoint = PARENT
        self.stop_heartbeat = threading.Event()
        self.best_rank = None

    def log(self, message: str) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a") as stream:
            stream.write(f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {message}\n")

    def status(self, stage: str, state: str, detail: str) -> None:
        atomic_json(self.root / "status.json", {
            "stage": stage, "status": state, "detail": detail,
            "training_started": self.training_started,
            "formal_training_started": self.training_started and stage.upper().startswith(("FORMAL", "AUTOSCALE", "EVAL")),
            "overnight_started": False, "updated_at": time.time(),
        })

    def heartbeat(self) -> None:
        while not self.stop_heartbeat.is_set():
            try:
                completed = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"], capture_output=True, text=True, check=False, timeout=10)
                gpu = completed.stdout.strip()
            except Exception as exc:
                gpu = f"query_error:{type(exc).__name__}"
            row = {"driver_pid": os.getpid(), "timestamp": time.time(), "elapsed_s": time.time() - self.started, "gpu_compute": gpu}
            atomic_json(self.root / "heartbeat.json", row)
            with (self.root / "memory.jsonl").open("a") as stream:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
            self.stop_heartbeat.wait(30.0)

    def run(self, args: list[str], timeout: int, label: str) -> None:
        self.log(f"START {label}: {' '.join(args)}")
        env = os.environ.copy()
        env["PYTHONPATH"] = f"{REPO}/scripts:{REPO}/src:{FALCON}"
        with self.log_path.open("a") as stream:
            completed = subprocess.run(args, cwd=REPO, env=env, stdout=stream,
                                       stderr=subprocess.STDOUT, timeout=timeout, check=False)
        self.log(f"END {label}: rc={completed.returncode}")
        if completed.returncode:
            raise RuntimeError(f"{label} failed rc={completed.returncode}")

    def video(self, policy: str, checkpoint: Path, name: str, canary: bool = False) -> Path:
        output = self.video_root / name
        report = self.root / "videos" / f"{name}.json"
        self.status("VIDEO_CANARY" if canary else "VIDEO_CORE_REEL", "RUNNING", str(output))
        args = [str(PYTHON), str(REPO / "scripts/cp1_14z_video_worker.py"),
                "--policy", policy, "--checkpoint", str(checkpoint),
                "--output", str(output), "--report", str(report), "--num-envs", "1"]
        if canary:
            args += ["--canary", "--duration", "1.0"]
        else:
            args += ["--duration", "6.0"]
        self.run(args, 900, "video_" + name)
        data = json.loads(report.read_text())
        if not (data.get("result_complete") and data.get("decode_first_frame")
                and data.get("decode_middle_frame") and data.get("decode_last_frame")):
            raise RuntimeError(f"video content contract failed: {report}")
        return output

    def copy_teacher(self, target: Path) -> None:
        target.mkdir(parents=True, exist_ok=True)
        for case in CASES:
            shutil.copy2(TEACHER / f"{case}.json", target / f"{case}.json")

    def eval_gate(self, update: int, checkpoint: Path, quick: bool) -> Path:
        eval_root = self.root / "evaluations" / f"adapter_{update}"
        student = eval_root / "student"
        teacher = eval_root / "teacher"
        student.mkdir(parents=True, exist_ok=True)
        self.copy_teacher(teacher)
        cases = CORE + ("stand",) if quick else CASES
        config_sha = json.loads(PAIRED_PROTOCOL.read_text())["config_sha"]
        for case in cases:
            self.status("EVAL_" + str(update), "RUNNING", f"{case} {update}")
            output = student / f"{case}.json"
            self.run([str(PYTHON), str(REPO / "scripts/cp1_14_case_eval.py"),
                      "--policy", "student", "--family-adapter", "--case", case,
                      "--output", str(output), "--checkpoint", str(checkpoint),
                      "--num-envs", "4", "--duration", "10.0", "--seed", "35",
                      "--pair-id", json.loads((teacher / f"{case}.json").read_text())["pair_id"],
                      "--config-sha", config_sha], 180, f"eval_{update}_{case}")
        if not quick:
            process = eval_root / "student_process_results.jsonl"
            with process.open("w") as stream:
                for case in cases:
                    stream.write(json.dumps({"case": case, "return_code": 0}) + "\n")
            self.run([str(PYTHON), str(REPO / "scripts/cp1_14x_manifest.py"),
                      "--policy", "student", "--input-dir", str(student),
                      "--process-results", str(process), "--output",
                      str(eval_root / "student_manifest.json"),
                      "--checkpoint-sha", sha256(checkpoint), "--config-sha", config_sha],
                     180, f"manifest_{update}")
            shutil.copy2(TEACHER_MANIFEST, eval_root / "teacher_manifest.json")
            self.run([str(PYTHON), str(REPO / "scripts/cp1_14x_compare.py"),
                      "--teacher-dir", str(teacher), "--student-dir", str(student),
                      "--run-root", str(eval_root)], 180, f"compare_{update}")
        gate = eval_root / "family_gate.json"
        args = [str(PYTHON), str(REPO / "scripts/cp1_14z_gate.py"),
                "--student-dir", str(student), "--teacher-dir", str(teacher),
                "--output", str(gate), "--update", str(update),
                "--checkpoint", str(checkpoint), "--parent-baseline", str(PARENT_BASELINE)]
        if quick:
            args.append("--quick")
        try:
            self.run(args, 180, f"gate_{update}")
        except RuntimeError:
            if gate.is_file():
                self.log(f"gate {update} returned nonzero; report retained")
            else:
                raise
        return gate

    def train(self, stage: str, start: int, end: int, envs: int, interval: int,
              resume: Path | None = None) -> Path:
        self.training_started = True
        self.status(stage, "RUNNING", f"adapter {start}->{end}, envs={envs}")
        args = [str(PYTHON), str(REPO / "scripts/cp1_14z_train_worker.py"),
                "--run-root", str(self.root), "--stage", stage,
                "--num-envs", str(envs), "--updates", str(end - start),
                "--checkpoint-interval", str(interval)]
        if resume is not None:
            args += ["--resume", str(resume)]
        self.run(args, 27000, "train_" + stage)
        result = json.loads((self.root / stage / "worker_result.json").read_text())
        if not result.get("completed"):
            raise RuntimeError(result.get("error", f"{stage} incomplete"))
        checkpoint = self.root / "checkpoints" / f"adapter_{end}.pt"
        source = self.root / stage / f"model_{end}.pt"
        if not source.is_file():
            candidates = sorted((self.root / stage).glob("model_*.pt"))
            if not candidates:
                raise RuntimeError(f"missing checkpoint for adapter {end}")
            source = max(candidates, key=lambda path: int(path.stem.split("_")[-1]))
        shutil.copy2(source, checkpoint)
        return checkpoint

    def rank_gate(self, gate_path: Path) -> None:
        try:
            data = json.loads(gate_path.read_text())
        except Exception:
            return
        if not data.get("valid") or data.get("core_direction_pass_count") != 4:
            return
        improvement = min(1.0 - float(data["translation_score_ratio"]),
                         1.0 - float(data["yaw_score_ratio"]))
        rank = (improvement, -float(data["combined_core_score"]),
                int(data["motion_majority_env_improved_count"]),
                -float(data["stand_translation_drift"]),
                -float(data["vx_pos_01_yaw_drift"]),
                -float(data["lower_action_delta_p99"]))
        if self.best_rank is None or rank > self.best_rank:
            self.best_rank, self.valid_gates = rank, self.valid_gates + [(int(data["update"]), gate_path)]
            update = int(data["update"])
            self.best_checkpoint = self.root / "checkpoints" / f"adapter_{update}.pt"
            self.video("adapter", self.best_checkpoint, f"robot_core_reel_adapter_{update}.mp4")

    def autoscale_allowed(self, gate: dict, gate200: dict | None) -> bool:
        finite = gate.get("finite", False) and gate.get("non_timeout_termination_count", 1) == 0
        ratios = (gate.get("translation_score_ratio", 99), gate.get("yaw_score_ratio", 99),
                  gate.get("combined_score_ratio", 99))
        safe = gate.get("core_direction_pass_count") == 4 and gate.get("motion_majority_env_improved_count", 0) >= 6
        drifts = (gate.get("stand_translation_drift", 99) <= 1.05 * gate.get("parent_stand_translation_drift", 1),
                  gate.get("stand_yaw_drift", 99) <= 1.05 * gate.get("parent_stand_yaw_drift", 1),
                  gate.get("vx_pos_01_yaw_drift", 99) <= 1.05 * gate.get("parent_vx_pos_01_yaw_drift", 1))
        if gate200 is not None:
            families_non_worse = (gate.get("translation_score_ratio", 99) <= gate200.get("translation_score_ratio", 99) * 1.0
                                  and gate.get("yaw_score_ratio", 99) <= gate200.get("yaw_score_ratio", 99) * 1.0)
        else:
            families_non_worse = True
        return bool(finite and ratios[0] <= .90 and ratios[1] <= .90 and ratios[2] <= .88
                    and safe and gate.get("core_majority_env_improved_count", 0) >= 3
                    and all(drifts) and gate.get("lower_action_delta_p99", 99) <= .25
                    and gate.get("upper_action_delta_max", 1) < 1e-6 and gate.get("torque_saturation_fraction_max", 99) <= gate.get("parent_torque_saturation_fraction_max", 0) * 1.05 and not gate.get("aggregate_majority_contradictions") and families_non_worse)

    def finalize(self, autoscale: bool, reason: str) -> None:
        atomic_json(self.root / "best_checkpoint.json", {
            "checkpoint": str(self.best_checkpoint.resolve()),
            "sha256": sha256(self.best_checkpoint), "update": 100 if self.best_checkpoint == PARENT else int(self.best_checkpoint.stem.split("_")[-1]),
            "selection": "frozen family-balanced ranking", "autoscale_authorized": autoscale,
        })
        self.video("parent" if self.best_checkpoint == PARENT else "adapter", self.best_checkpoint, "robot_core_reel_best.mp4")
        manifest = {"video_root": str(self.video_root), "videos": []}
        for path in sorted(self.video_root.glob("*.mp4")):
            report = self.root / "videos" / (path.stem + ".json")
            item = {"path": str(path.resolve()), "sha256": sha256(path), "file_size": path.stat().st_size}
            if report.is_file():
                item.update(json.loads(report.read_text()))
            manifest["videos"].append(item)
        atomic_json(self.root / "video_manifest.json", manifest)
        atomic_json(self.root / "final_summary.json", {
            "status": "COMPLETED" if reason == "complete" else "BLOCKED",
            "reason": reason, "autoscale_authorized": autoscale,
            "best_checkpoint": str(self.best_checkpoint.resolve()),
            "best_checkpoint_sha256": sha256(self.best_checkpoint),
            "valid_gates": [u for u, _ in self.valid_gates],
        })
        self.status("COMPLETED" if reason == "complete" else "BLOCKED",
                    "COMPLETED" if reason == "complete" else "FAILED", reason)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    ap.add_argument("--video-root", type=Path, required=True)
    args = ap.parse_args()
    c = Campaign(args.run_root, args.video_root)
    c.root.mkdir(parents=True, exist_ok=True)
    c.video_root.mkdir(parents=True, exist_ok=True)
    heartbeat_thread = threading.Thread(target=c.heartbeat, name="cp1_14z_heartbeat", daemon=True)
    heartbeat_thread.start()
    atomic_json(c.root / "provenance.json", {
        "stage": "CP1_14Z_FAMILY_ISOLATED_PRECISION_ADAPTER_FINETUNE_AND_ROBOT_VIDEO",
        "parent_checkpoint": str(PARENT), "parent_sha256": PARENT_SHA,
        "official_onnx": str(ONNX), "official_onnx_sha256": ONNX_SHA,
        "falcon_snapshot_commit": "a967a6d8494f57777cf8d266a644ac8e45833301",
        "rejected_parent_names": ["model_150.pt", "model_200.pt", "model_102.pt"],
        "rejected_checkpoints": {
            "model150": {"path": str(REPO / "runs/cp1_14y_bounded_300_autoscale_20260803_114228/checkpoints/model_150.pt"), "sha256": "a1eaa4d1f24ee5e0dd847e2bf7bb7bf3c2b3f00fb8823ef9b1e20cb17a90d916"},
            "model200": {"path": str(REPO / "runs/cp1_14y_bounded_300_autoscale_20260803_114228/checkpoints/model_200.pt"), "sha256": "602610bf3d795712ea8021343e6625f38074fd9acd55d9e896095d5fd6fdc4c4"},
            "trace_model102": {"path": str(REPO / "runs/cp1_14y_signal_trace_20260803_105729/trace_256/model_102.pt"), "sha256": "2c6501c0b15e461a217877bd2ad5ad7219dabfa6c61f3f0cd23d02b942c9e50f"},
        },
        "canonical_teacher_source": str(TEACHER), "canonical_teacher_manifest_sha256": sha256(TEACHER_MANIFEST),
        "cp1_14x_source": str(TEACHER.parent), "cp1_14y_failure_source": str(PARENT_BASELINE.parent),
        "initialization_equivalence_max_abs_error": 0.0,
        "source_sha256": {name: sha256(REPO / name) for name in ("src/falcon_g1/cp1_14z_family.py", "src/falcon_g1/cp1_14z_video.py", "scripts/cp1_14z_campaign.py", "scripts/cp1_14z_driver.sh", "scripts/cp1_14z_train_worker.py", "scripts/cp1_14z_video_worker.py", "scripts/cp1_14z_gate.py")},
        "original_shared_policy_continuation": "REJECTED",
        "policy_route": "FALCON_ONNX_INITIALIZED_NATIVE_LOWER_WITH_FAMILY_ISOLATED_PRECISION_ADAPTERS",
        "base_frozen": True, "trainable_modules": ["stand_adapter", "translation_adapter", "yaw_adapter", "critic"],
        "adapter_zero_init": True, "adapter_lr": 1e-4, "critic_lr": 1e-4,
        "reward_unchanged": True, "command_sampler_unchanged": True,
        "no_box": True, "no_force": True, "video_root": str(c.video_root),
        "renderer": "REAL_ISAAC_SIM_RENDER",
    })
    atomic_json(c.root / "resolved_config.json", {"smoke_num_envs": 64, "smoke_updates": 2, "capacity_num_envs": 2048, "capacity_updates": 2, "capacity_oom_fallback": 1024, "bounded_adapter_target": 300, "autoscale_target": 1000, "checkpoint_interval_bounded": 25, "checkpoint_interval_autoscale": 50, "actor_adapter_lr": 1e-4, "critic_lr": 1e-4, "teacher_coefficient_unchanged": True, "action_std_frozen_to_parent": True, "camera": "fixed 640x360 pinhole [3,3,1.8] -> [0,0,0.65]", "eval_num_envs": 4, "eval_duration_s": 10.0, "eval_timeout_s": 180})
    atomic_json(c.root / "policy_contract.json", {"family_contract_version": "CP1_14Z_FAMILY_ISOLATED_ADAPTER_V1", "parent_frozen": True, "action_std_frozen": True})
    atomic_json(c.root / "adapter_mask_contract.json", {"translation": "abs(vx/vy)>eps", "yaw": "abs(wz)>eps", "stand": "neither", "future_arc": "translation+yaw"})
    atomic_json(c.root / "family_progress_metric.json", {"metric_name": "CP1_14Z_FAMILY_PROGRESS_V1", "translation": "median(vx_pos_0.1,vx_neg_0.1)", "yaw": "median(yaw_pos_0.1,yaw_neg_0.1)", "combined": "median(core)"})
    c.status("VIDEO_CANARY", "RUNNING", "parent model100 canary")
    try:
        baseline = c.root / "parent_baseline_gate.json"
        c.run([str(PYTHON), str(REPO / "scripts/cp1_14z_gate.py"), "--student-dir",
               str(REPO / "runs/cp1_14x_canonical_student_eval_20260803_095721/student"),
               "--teacher-dir", str(TEACHER), "--output", str(baseline), "--update", "100",
               "--checkpoint", str(PARENT), "--parent-baseline", str(PARENT_BASELINE)], 180, "parent_baseline_gate")
        c.video("parent", PARENT, "canary_model100_stand.mp4", canary=True)
        c.video("parent", PARENT, "robot_core_reel_parent_model100.mp4")
        c.status("SMOKE", "RUNNING", "64 env x2")
        c.train("smoke_64", 0, 2, 64, 2)
        c.status("CAPACITY", "RUNNING", "2048 env x2")
        try:
            c.train("capacity_2048", 0, 2, 2048, 2)
        except Exception as exc:
            evidence = str(exc)
            result_path = c.root / "capacity_2048/worker_result.json"
            if result_path.is_file():
                evidence += result_path.read_text()
            oom = any(token in evidence.lower() for token in ("out of memory", "outofmemoryerror", "cublas_status_alloc_failed"))
            if not oom:
                raise
            c.log("authorized real CUDA OOM fallback to 1024")
            c.train("capacity_1024_fallback", 0, 2, 1024, 2)
        previous = None
        quick_reports = []
        for update in range(25, 301, 25):
            checkpoint = c.train(f"formal_{update}", 0 if previous is None else update - 25,
                                 update, 2048, 25, previous)
            previous = checkpoint
            if update not in (25, 50, 100, 150, 200, 300):
                continue
            gate = c.eval_gate(update, checkpoint, update in (25, 50))
            gate_data = json.loads(gate.read_text())
            if not gate_data.get("valid", False):
                raise RuntimeError(f"adapter {update} hard safety gate failed")
            c.rank_gate(gate)
            if update in (25, 50):
                quick_reports.append(gate_data)
                if len(quick_reports) == 2:
                    t = [x["translation_score_ratio"] for x in quick_reports]
                    y = [x["yaw_score_ratio"] for x in quick_reports]
                    if (t[0] > 1.05 and t[1] > 1.05) or (y[0] > 1.05 and y[1] > 1.05):
                        raise RuntimeError("same command family regressed >5% at adapter25 and adapter50")
                    if (t[1] < 1.0 and y[1] > 1.10) or (y[1] < 1.0 and t[1] > 1.10):
                        raise RuntimeError("cross-family sacrifice exceeded 10%")
        gate300 = c.root / "evaluations/adapter_300/family_gate.json"
        gate300_data = json.loads(gate300.read_text()) if gate300.is_file() else {}
        gate200 = c.root / "evaluations/adapter_200/family_gate.json"
        gate200_data = json.loads(gate200.read_text()) if gate200.is_file() else None
        autoscale = c.autoscale_allowed(gate300_data, gate200_data)
        atomic_json(c.root / "autoscale_gate.json", {"autoscale_authorized": autoscale, "update300": gate300_data, "reason": "all frozen CP1.14Z requirements" if autoscale else "update300 gate not fully satisfied"})
        if autoscale:
            previous = c.root / "checkpoints/adapter_300.pt"
            previous_update = 300
            y2_started = time.time()
            for update in (500, 750, 1000):
                if time.time() - y2_started >= 27000:
                    c.log("Y2 wall clock limit reached; latest checkpoint retained")
                    break
                checkpoint = c.train(f"autoscale_{update}", previous_update, update, 2048, 50, previous)
                gate = c.eval_gate(update, checkpoint, False)
                gate_data = json.loads(gate.read_text())
                if not gate_data.get("valid", False):
                    c.log(f"Y2 early stop at {update}: hard gate")
                    break
                c.rank_gate(gate)
                previous = checkpoint
                previous_update = update
        c.stop_heartbeat.set()
        c.finalize(autoscale, "complete")
        return 0
    except Exception as exc:
        c.log(f"FATAL {type(exc).__name__}: {exc}")
        atomic_json(c.root / "final_summary.json", {"status": "BLOCKED", "error": type(exc).__name__ + ": " + str(exc)})
        c.status("FAILED", "FAILED", type(exc).__name__ + ": " + str(exc))
        c.stop_heartbeat.set()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
