#!/usr/bin/env python3
"""Controlled Stage-A1D true-lean and velocity curriculum.

This campaign is deliberately independent of the historical long-campaign
checkpoints.  It copies only the exact actors recovered from the pinned
official FALCON ONNX, trains the lower sagittal contract in a no-box task, and
stops before any upper-posture adaptation.  Every training worker is isolated
in tmux and every deployment case uses the existing frozen IsaacLab evaluator.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shlex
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
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
POSTURE_SOURCE = Path(
    "/root/autodl-tmp/robotics/runs/stage_a0_final_pushing_posture_selection_20260809_063251/"
    "stage_a0_final_pushing_posture_selection.json"
)
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
FALCON_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
SIX_RAD = math.radians(6.0)
PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
PYTHONPATH_VALUE = ":".join((str(REPO / "scripts"), str(REPO / "src"), str(FALCON)))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value):
    try:
        import numpy as np
        import torch
        if isinstance(value, torch.Tensor):
            return clean(value.detach().cpu().tolist())
        if isinstance(value, np.ndarray):
            return clean(value.tolist())
        if isinstance(value, np.generic):
            return clean(value.item())
    except Exception:
        pass
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, (str, bool, int)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def nested(payload: dict, *keys: str, default=None):
    value = payload
    for key in keys:
        if not isinstance(value, dict) or key not in value:
            return default
        value = value[key]
    return value


def ratio(numerator, denominator):
    if numerator is None or denominator in (None, 0):
        return None
    return float(numerator) / float(denominator)


def no_contact(report: dict) -> bool:
    return not bool(nested(report, "unexpected_nonfoot_contact_over5N", "present", default=False))


def no_fall(report: dict) -> bool:
    return not bool(report.get("fall"))


def relative_metrics(report: dict, baseline: dict) -> dict:
    return {
        "Rx": ratio(nested(report, "displacement", "delta_x_m"), nested(baseline, "displacement", "delta_x_m")),
        "Rroot": ratio(nested(report, "root_tracking", "E_root"), nested(baseline, "root_tracking", "E_root")),
        "Rline": ratio(nested(report, "pushing_geometry", "e_push_line_m"), nested(baseline, "pushing_geometry", "e_push_line_m")),
    }


def stance_judgement(report: dict) -> dict:
    waist = nested(report, "waist_tracking", default={})
    gate = {
        "E_waist_le_0.035": waist.get("E_waist_pitch_rad") is not None and waist["E_waist_pitch_rad"] <= 0.035,
        "no_fall": no_fall(report),
        "no_nonfoot_contact": no_contact(report),
        "full_rollout": int(report.get("physics_steps", 0)) == 2200,
    }
    return {"gate": gate, "pass": bool(all(gate.values()))}


def velocity_judgement(report: dict, baseline: dict) -> dict:
    relative = relative_metrics(report, baseline)
    waist = nested(report, "waist_tracking", default={})
    gate = {
        "E_waist_le_0.035": waist.get("E_waist_pitch_rad") is not None and waist["E_waist_pitch_rad"] <= 0.035,
        "Rx_ge_0.90": relative["Rx"] is not None and relative["Rx"] >= 0.90,
        "Rroot_le_1.25": relative["Rroot"] is not None and relative["Rroot"] <= 1.25,
        "Rline_le_1.25": relative["Rline"] is not None and relative["Rline"] <= 1.25,
        "no_fall": no_fall(report),
        "no_nonfoot_contact": no_contact(report),
    }
    return {"relative": relative, "gate": gate, "pass": bool(all(gate.values()))}


def retention_judgement(report: dict, baseline: dict) -> dict:
    values = {
        "Retain_forward": ratio(nested(report, "displacement", "delta_x_m"), nested(baseline, "displacement", "delta_x_m")),
        "Retain_root": ratio(nested(report, "root_tracking", "E_root"), nested(baseline, "root_tracking", "E_root")),
        "Retain_line": ratio(nested(report, "pushing_geometry", "e_push_line_m"), nested(baseline, "pushing_geometry", "e_push_line_m")),
        "no_fall": no_fall(report),
        "no_nonfoot_contact": no_contact(report),
    }
    values["pass"] = bool(
        values["Retain_forward"] is not None and values["Retain_forward"] >= 0.95
        and values["Retain_root"] is not None and values["Retain_root"] <= 1.15
        and values["Retain_line"] is not None and values["Retain_line"] <= 1.25
        and values["no_fall"] and values["no_nonfoot_contact"]
    )
    return values


def summarize_waist(report: dict) -> dict:
    waist = nested(report, "waist_tracking", default={})
    displacement = nested(report, "displacement", default={})
    root = nested(report, "root_tracking", default={})
    return {
        "actual_waist_median_deg": None if waist.get("actual_rad_median") is None else math.degrees(float(waist["actual_rad_median"])),
        "actual_waist_min_deg": None if waist.get("actual_rad_min") is None else math.degrees(float(waist["actual_rad_min"])),
        "actual_waist_max_deg": None if waist.get("actual_rad_max") is None else math.degrees(float(waist["actual_rad_max"])),
        "E_waist_rad": waist.get("E_waist_pitch_rad"),
        "delta_x_m": displacement.get("delta_x_m"),
        "delta_y_m": displacement.get("delta_y_m"),
        "delta_yaw_rad": displacement.get("delta_yaw_rad"),
        "E_root": root.get("E_root"),
        "E_vx": root.get("E_vx"),
        "E_vy": root.get("E_vy"),
        "E_wz": root.get("E_wz"),
        "fall": report.get("fall"),
        "fall_reason": report.get("fall_reason"),
        "nonfoot_contact": nested(report, "unexpected_nonfoot_contact_over5N", "present", default=None),
        "side_video": nested(report, "videos", "side", "path"),
        "overview_video": nested(report, "videos", "overview", "path"),
    }


class Campaign:
    def __init__(self, args):
        self.args = args
        self.start = time.time()
        self.ppo_stop = self.start + float(args.ppo_minutes) * 60.0
        self.deadline = self.start + float(args.max_hours) * 3600.0
        self.root = args.run_root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.sessions: set[str] = set()
        self.records = {"workers": [], "exports": [], "evaluations": [], "commands": [], "events": []}
        self.stats: list[dict] = []
        self.current: Path | None = None
        self.current_iteration = 0
        self._write_watchdog()
        signal.signal(signal.SIGTERM, self._signal_stop)
        signal.signal(signal.SIGINT, self._signal_stop)

    def _write_watchdog(self) -> None:
        write_json(self.root / "watchdog.json", {
            "campaign": "STAGE_A1D_TRUE_LEAN_VELOCITY_CURRICULUM",
            "start_unix_s": self.start,
            "ppo_stop_unix_s": self.ppo_stop,
            "hard_stop_unix_s": self.deadline,
            "max_actor_iterations": 150,
            "ppo_budget_s": float(self.args.ppo_minutes) * 60.0,
            "total_budget_s": float(self.args.max_hours) * 3600.0,
            "tmux_required_for_training": True,
        })

    def status(self, value: str, **extra) -> None:
        write_json(self.root / "campaign_status.json", {"status": value, "elapsed_s": time.time() - self.start, **extra})

    def _signal_stop(self, signum, _frame):
        self.records["events"].append({"event": "signal", "signal": int(signum), "time": time.time()})
        self.cleanup_sessions()
        self.status("STOPPED_BY_SIGNAL")
        raise SystemExit(128 + signum)

    def cleanup_sessions(self) -> None:
        for session in list(self.sessions):
            subprocess.run(["tmux", "kill-session", "-t", session], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            self.sessions.discard(session)

    def _tmux_alive(self, session: str) -> bool:
        return subprocess.run(["tmux", "has-session", "-t", session], check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0

    def run_tmux(self, label: str, command: list[str], timeout_s: float, cutoff: float, allow_nonzero: bool = False) -> None:
        if time.time() >= self.deadline:
            raise RuntimeError("CAMPAIGN_HARD_WATCHDOG_EXPIRED")
        command_dir = self.root / "commands"
        command_dir.mkdir(parents=True, exist_ok=True)
        log_path = command_dir / f"{label}.log"
        started = time.time()
        session = "stage_a1d_" + str(os.getpid()) + "_" + "".join(char if char.isalnum() else "_" for char in label)
        if len(session) > 100:
            session = session[:100]
        shell = f"exec env PYTHONPATH={shlex.quote(PYTHONPATH_VALUE)} {shlex.join(command)} > {shlex.quote(str(log_path))} 2>&1"
        launch = subprocess.run(["tmux", "new-session", "-d", "-s", session, "bash", "-lc", shell], check=False, capture_output=True, text=True)
        if launch.returncode != 0:
            raise RuntimeError(f"TMUX_LAUNCH_FAILED:{label}:{launch.stderr.strip()}")
        self.sessions.add(session)
        self.records["commands"].append({"label": label, "argv": command, "tmux_session": session, "log": str(log_path), "started_unix_s": started})
        write_json(command_dir / f"{label}.json", self.records["commands"][-1])
        timed_out = False
        while self._tmux_alive(session):
            now = time.time()
            if now >= cutoff or now - started >= timeout_s:
                timed_out = True
                subprocess.run(["tmux", "kill-session", "-t", session], check=False)
                break
            time.sleep(2.0)
        self.sessions.discard(session)
        event = {"event": "command_finished", "label": label, "tmux_session": session, "log": str(log_path), "elapsed_s": time.time() - started, "timed_out": timed_out}
        self.records["events"].append(event)
        write_json(self.root / "campaign_records.json", self.records)
        if timed_out:
            raise RuntimeError(f"COMMAND_TIMEOUT:{label}")

    def prepare(self) -> None:
        if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("FROZEN_OFFICIAL_ONNX_SHA_MISMATCH")
        for path in (FROZEN_USD, POSTURE_SOURCE, SOURCE_ARTIFACTS / "lower_actor_recovered.pt", SOURCE_ARTIFACTS / "upper_actor_recovered.pt"):
            if not path.is_file():
                raise RuntimeError(f"REQUIRED_PROVENANCE_MISSING:{path}")
        artifact_root = self.root / "artifacts"
        artifact_root.mkdir(parents=True, exist_ok=True)
        names = ("lower_actor_recovered.pt", "upper_actor_recovered.pt", "actor_recovery_manifest.json", "bootstrap_actor.onnx")
        for name in names:
            source = SOURCE_ARTIFACTS / name
            if not source.is_file():
                raise RuntimeError(f"EXACT_RECOVERED_ARTIFACT_MISSING:{source}")
            shutil.copy2(source, artifact_root / name)
        manifest = None
        manifest_path = SOURCE_ARTIFACTS / "actor_recovery_manifest.json"
        if manifest_path.is_file():
            manifest = json.loads(manifest_path.read_text())
        write_json(self.root / "provenance.json", {
            "campaign": "STAGE_A1D_TRUE_LEAN_VELOCITY_CURRICULUM",
            "source_campaign": str(SOURCE_CAMPAIGN),
            "forbidden_initializations": ["stage_a_long_campaign_20260809_173024", "prior_A1_A2_checkpoints"],
            "exact_recovered_actors": {
                name: {"source": str(SOURCE_ARTIFACTS / name), "copied": str(artifact_root / name), "sha256": sha256(SOURCE_ARTIFACTS / name)}
                for name in ("lower_actor_recovered.pt", "upper_actor_recovered.pt")
            },
            "recovery_manifest": manifest,
            "official_onnx": {"path": str(OFFICIAL_ONNX), "sha256": sha256(OFFICIAL_ONNX), "expected_sha256": OFFICIAL_SHA},
            "falcon_commit": FALCON_COMMIT,
            "frozen_usd": {"path": str(FROZEN_USD), "sha256": sha256(FROZEN_USD)},
            "posture_source": {"path": str(POSTURE_SOURCE), "sha256": sha256(POSTURE_SOURCE), "use_in_A1D": "q0/default upper only; no pushing target"},
            "contract": {"obs": 575, "action": 29, "lower": 15, "upper": 14, "dt": 0.005, "decimation": 4, "action_scale": 0.25, "box": False, "contact": False, "force": False},
            "target": {"upper": "default/q0", "waist_pitch_deg": 6.0, "command_direction": "forward", "velocity_levels_mps": [0.0, 0.1, 0.2, 0.3]},
            "prior_result_reclassification": "A1 locomotion gate PASS but torso tracking FAIL; prior A1/A2 posture conclusion invalid for true lean",
        })
        self.status("PREPARED")

    def launch_worker(
        self,
        label: str,
        mode: str,
        iterations: int,
        actor_mode: str,
        resume: Path | None,
        lower_lr: float,
        curriculum_start: int,
        force_stance: bool = False,
        unfreeze_last_hidden: bool = False,
        save_iterations: str | None = None,
    ) -> tuple[Path, dict]:
        if time.time() >= self.ppo_stop:
            raise RuntimeError("PPO_STOP_DEADLINE_REACHED")
        command = [
            str(PYTHON), str(REPO / "scripts/stage_a_isaaclab_train_worker.py"),
            "--run-root", str(self.root), "--mode", mode, "--num-envs", str(self.args.num_envs),
            "--iterations", str(iterations), "--deadline-epoch", str(self.ppo_stop),
            "--campaign-start-epoch", str(self.start), "--label", label, "--seed", str(self.args.seed),
            "--anchor-total", "0.40", "--lower-actor-lr", str(lower_lr), "--upper-actor-lr", "1.0e-5",
            "--stage-mode", "A1D", "--curriculum-iteration-start", str(curriculum_start),
            "--actor-update-mode", actor_mode, "--bootstrap-artifact-root", str(self.root / "artifacts"),
        ]
        if resume is not None:
            command += ["--resume", str(resume), "--logical-iteration-start", str(curriculum_start)]
        if actor_mode == "lower":
            command += [
                "--lower-update-contract", "sagittal",
                "--teacher-lower-path", str(self.root / "artifacts/lower_actor_recovered.pt"),
            ]
        if force_stance:
            command.append("--a1d-force-stance")
        if unfreeze_last_hidden:
            command.append("--unfreeze-last-hidden")
        if save_iterations:
            command += ["--save-iterations", save_iterations]
        self.status("TRAINING", label=label, curriculum_iteration=curriculum_start, actor_mode=actor_mode, force_stance=force_stance)
        self.run_tmux(label, command, timeout_s=max(300.0, min(55.0 * 60.0, self.ppo_stop - time.time() + 120.0)), cutoff=self.ppo_stop)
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
        self.stats.extend(json.loads(Path(result["iteration_stats"]).read_text()).get("stats", []))
        self.current_iteration = int(result.get("iterations_completed", curriculum_start + iterations))
        return final, result

    def train_chunk(self, label: str, target_iteration: int, lower_lr: float, force_stance: bool = False, unfreeze_last_hidden: bool = False) -> tuple[Path, dict, dict]:
        source = self.current
        if source is None:
            raise RuntimeError("TRAINING_SOURCE_CHECKPOINT_MISSING")
        start = self.current_iteration
        iterations = int(target_iteration - start)
        if iterations <= 0:
            raise RuntimeError(f"NONPOSITIVE_TRAIN_CHUNK:{label}:{start}->{target_iteration}")
        save_iterations = ",".join(str(value) for value in (15, 30, 49, 70, 100, 130, target_iteration))
        final, result = self.launch_worker(label, "train", iterations, "lower", source, lower_lr, start, force_stance, unfreeze_last_hidden, save_iterations)
        diagnosis = self.worker_diagnosis(result)
        if diagnosis["divergent"] and not unfreeze_last_hidden:
            self.records["events"].append({"event": "divergence_detected", "label": label, "from_checkpoint": str(source), "diagnosis": diagnosis, "retry": "lr_half"})
            write_json(self.root / "campaign_records.json", self.records)
            final, result = self.launch_worker(label + "_retry_lrhalf", "train", iterations, "lower", source, lower_lr * 0.5, start, force_stance, unfreeze_last_hidden, save_iterations)
            diagnosis = self.worker_diagnosis(result)
            if diagnosis["divergent"]:
                raise RuntimeError(f"DIVERGENCE_UNRECOVERED:{label}:{diagnosis}")
        return final, result, diagnosis

    @staticmethod
    def worker_diagnosis(result: dict) -> dict:
        stats_path = result.get("iteration_stats")
        stats = []
        if stats_path and Path(stats_path).is_file():
            stats = json.loads(Path(stats_path).read_text()).get("stats", [])
        finite = all(all(bool(value) for value in stat.get("finite", {}).values()) for stat in stats)
        kl = [abs(float(value)) for stat in stats for key, value in stat.get("loss", {}).items() if str(key).startswith("KL") and isinstance(value, (int, float))]
        losses = [abs(float(value)) for stat in stats for value in stat.get("loss", {}).values() if isinstance(value, (int, float))]
        max_kl, max_loss = max(kl, default=0.0), max(losses, default=0.0)
        divergent = (not finite) or max_kl > 5.0 or max_loss > 1.0e8
        return {"finite": finite, "divergent": divergent, "max_kl": max_kl, "max_abs_loss": max_loss, "stats": len(stats)}

    def export(self, label: str, checkpoint: Path) -> Path:
        output = self.root / "artifacts" / "onnx" / f"{label}.onnx"
        report = self.root / "artifacts" / "onnx" / f"{label}_export.json"
        self.status("EXPORTING", label=label)
        self.run_tmux(
            "export_" + label,
            [str(PYTHON), str(REPO / "scripts/stage_a_checkpoint_export.py"), "--checkpoint", str(checkpoint), "--output", str(output), "--report", str(report)],
            timeout_s=600.0, cutoff=self.deadline,
        )
        if not report.is_file():
            raise RuntimeError(f"EXPORT_REPORT_MISSING:{label}")
        payload = json.loads(report.read_text())
        self.records["exports"].append(payload)
        write_json(self.root / "campaign_records.json", self.records)
        if payload.get("status") != "PASS" or not output.is_file():
            raise RuntimeError(f"EXPORT_FAILED:{label}")
        return output

    def evaluate(
        self,
        label: str,
        policy: Path,
        posture_id: str = "Q0",
        waist_pitch_rad: float | None = None,
        vx: float = 0.3,
        vy: float = 0.0,
        wz: float = 0.0,
        stance_only: bool = False,
        forensic: bool = False,
        zero_upper_residual: bool = False,
        views: str = "side,overview",
    ) -> dict:
        eval_root = self.root / "eval" / label
        command = [
            str(PYTHON), str(REPO / "scripts/stage_a_no_box_evaluator.py"),
            "--run-root", str(eval_root), "--label", label, "--policy-onnx", str(policy),
            "--posture-id", posture_id, "--seed", str(self.args.seed), "--views", views,
            "--vx", str(vx), "--vy", str(vy), "--wz", str(wz), "--allow-partial-report",
        ]
        if waist_pitch_rad is not None:
            command += ["--waist-pitch-rad", str(waist_pitch_rad)]
        if stance_only:
            command.append("--stance-only")
        if forensic:
            command.append("--forensic-target-injection")
        if zero_upper_residual:
            command.append("--zero-upper-residual")
        self.status("EVALUATING", label=label, posture_id=posture_id, vx=vx, stance_only=stance_only, forensic=forensic)
        self.run_tmux("eval_" + label, command, timeout_s=15.0 * 60.0, cutoff=self.deadline, allow_nonzero=True)
        report_path = eval_root / f"{label}.json"
        if not report_path.is_file():
            raise RuntimeError(f"EVALUATION_REPORT_MISSING:{label}")
        report = json.loads(report_path.read_text())
        self.records["evaluations"].append({"label": label, "report": str(report_path), "status": report.get("status"), "policy": str(policy), "video_paths": nested(report, "videos", default={})})
        write_json(self.root / "campaign_records.json", self.records)
        return report

    def write_training_curve(self) -> None:
        write_json(self.root / "training_curve.json", {"stats": self.stats})
        loss_keys = sorted({key for stat in self.stats for key in stat.get("loss", {})})
        reward_keys = sorted({key for stat in self.stats for key in stat.get("reward_terms", {})})
        fields = ["iteration", "collection_s", "learn_s", "action_std_lower", "action_std_upper"] + [f"loss:{key}" for key in loss_keys] + [f"reward:{key}" for key in reward_keys]
        with (self.root / "training_curve.csv").open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for stat in self.stats:
                row = {
                    "iteration": stat.get("iteration"), "collection_s": stat.get("collection_s"), "learn_s": stat.get("learn_s"),
                    "action_std_lower": nested(stat, "action_std", "lower_body"), "action_std_upper": nested(stat, "action_std", "upper_body"),
                }
                row.update({f"loss:{key}": nested(stat, "loss", key) for key in loss_keys})
                row.update({f"reward:{key}": nested(stat, "reward_terms", key) for key in reward_keys})
                writer.writerow(row)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            x = [stat.get("iteration") for stat in self.stats]
            fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
            for key in ("tracking_lin_vel_x", "tracking_lin_vel_y", "tracking_ang_vel", "tracking_waist_dofs_stance", "tracking_waist_dofs_tapping", "penalty_torso_orientation"):
                y = [nested(stat, "reward_terms", key) for stat in self.stats]
                if any(value is not None for value in y):
                    axes[0].plot(x, y, label=key)
            for key in ("KL_lower_body", "Surrogate_lower_body", "Value_lower_body"):
                y = [nested(stat, "loss", key) for stat in self.stats]
                if any(value is not None for value in y):
                    axes[1].plot(x, y, label=key)
            y = [nested(stat, "command_summary", "phase_max_rad") for stat in self.stats]
            axes[2].plot(x, y, label="waist curriculum max")
            y = [nested(stat, "command_summary", "velocity_max_mps") for stat in self.stats]
            axes[2].plot(x, y, label="velocity curriculum max")
            for axis, title in zip(axes, ("Reward terms", "PPO diagnostics", "A1D command curriculum")):
                axis.set_title(title); axis.grid(True, alpha=0.25); axis.legend(loc="best", fontsize=7)
            axes[-1].set_xlabel("logical actor iteration")
            fig.tight_layout(); fig.savefig(self.root / "training_curve.png", dpi=140); plt.close(fig)
        except Exception as exc:
            write_json(self.root / "training_curve_plot_error.json", {"error": f"{type(exc).__name__}: {exc}"})

    def a2_residual_analysis(self, normal_report: dict, zero_report: dict) -> dict:
        def one(report: dict) -> dict:
            trace_path = Path(nested(report, "forensic_target_injection", "trace_npz", default=""))
            if not trace_path.is_file():
                return {"status": "TRACE_MISSING"}
            import numpy as np
            with np.load(trace_path) as data:
                desired = np.asarray(data["desired_upper_q_14d"], dtype=np.float64)
                ref = np.asarray(data["actual_ref_upper_dof_pos_14d"], dtype=np.float64)
                raw = np.asarray(data["raw_policy_action_29d"], dtype=np.float64)
                applied = np.asarray(data["policy_action_29d"], dtype=np.float64)
                pd_target = np.asarray(data["upper_pd_target_14d"], dtype=np.float64)
                actual = np.asarray(data["actual_upper_q_14d"], dtype=np.float64)
                waist = np.asarray(data["actual_waist_pitch_rad"], dtype=np.float64)
            return {
                "status": "PASS",
                "trace_npz": str(trace_path),
                "steps": int(len(actual)),
                "upper_ref_mae_to_target_rad": float(np.mean(np.abs(ref - desired))),
                "upper_residual_raw_mean_abs": float(np.mean(np.abs(raw[:, 15:]))),
                "upper_residual_raw_max_abs": float(np.max(np.abs(raw[:, 15:]))),
                "upper_residual_applied_mean_abs": float(np.mean(np.abs(applied[:, 15:]))),
                "upper_residual_applied_max_abs": float(np.max(np.abs(applied[:, 15:]))),
                "pd_target_mae_to_target_rad": float(np.mean(np.abs(pd_target - desired))),
                "actual_upper_mae_to_target_rad": float(np.mean(np.abs(actual - desired))),
                "actual_upper_p95_to_target_rad": float(np.percentile(np.abs(actual - desired), 95)),
                "actual_upper_max_to_target_rad": float(np.max(np.abs(actual - desired))),
                "actual_waist_median_deg": float(math.degrees(np.median(waist))),
                "actual_waist_mae_to_6deg_rad": float(np.mean(np.abs(waist - SIX_RAD))),
                "target_assertions": nested(report, "forensic_target_injection", "target_assertions", default={}),
                "side_video": nested(report, "videos", "side", "path"),
                "overview_video": nested(report, "videos", "overview", "path"),
            }

        normal = one(normal_report)
        zero = one(zero_report)
        classification = "INCONCLUSIVE"
        if normal.get("status") == "PASS" and zero.get("status") == "PASS":
            a = float(normal["actual_upper_mae_to_target_rad"])
            b = float(zero["actual_upper_mae_to_target_rad"])
            if a > 1.0e-8 and b <= 0.80 * a and float(normal["upper_residual_applied_mean_abs"]) > 1.0e-4:
                classification = "STOCK_UPPER_RESIDUAL_OOD_OR_DESTRUCTIVE"
            elif a > 0.08 and b > 0.08:
                classification = "PD_TORQUE_OR_WORKSPACE"
            else:
                classification = "MIXED_OR_INCONCLUSIVE"
        return {
            "target": "Z074_BETA06 full precision upper q, waist=6deg, vx=0 stance",
            "normal_residual_actor_A": normal,
            "zero_upper_residual_diagnostic_B": zero,
            "classification_rule": "B actual-upper MAE <= 0.8*A with nonzero A residual => residual/OOD; both MAE > 0.08 rad => PD/torque/workspace; otherwise mixed",
            "UPPER_FAILURE_CLASSIFICATION": classification,
        }

    def run(self) -> dict:
        self.prepare()
        warmup, warmup_result = self.launch_worker(
            "critic_warmup", "warmup", 5, "none", None, 5.0e-6, 0,
            save_iterations=None,
        )
        self.current = warmup
        bootstrap_checkpoint = Path(warmup_result["bootstrap_checkpoint"]["checkpoint"])
        bootstrap_policy = self.export("iter0000_exact_actor", bootstrap_checkpoint)
        q0_baseline = self.evaluate("reference_q0", bootstrap_policy, vx=0.3, views="side,overview")

        stance_rows = []
        for target_iteration, target_deg in ((15, 2), (30, 4), (49, 6)):
            self.current, worker_result, diagnosis = self.train_chunk(
                f"stance_beta{target_deg:02d}_iter{target_iteration:03d}", target_iteration, 5.0e-6,
            )
            policy = self.export(f"stance_beta{target_deg:02d}_iter{target_iteration:03d}", self.current)
            report = self.evaluate(
                f"stance_beta{target_deg:02d}_iter{target_iteration:03d}", policy,
                waist_pitch_rad=math.radians(target_deg), vx=0.0, stance_only=True,
            )
            row = {
                "stage": "stance",
                "target_iteration": target_iteration,
                "target_waist_deg": target_deg,
                "checkpoint": str(self.current),
                "policy_onnx": str(policy),
                "worker_diagnosis": diagnosis,
                "metrics": summarize_waist(report),
                "judgement": stance_judgement(report),
                "report": report,
            }
            stance_rows.append(row)
            write_json(self.root / "stance_progress.json", {"rows": stance_rows})
            self.write_training_curve()

        stance_final = stance_rows[-1]
        if not stance_final["judgement"]["pass"]:
            # One bounded rescue is allowed for the explicit row-only failure.
            self.current, worker_result, diagnosis = self.train_chunk(
                "stance_beta06_rescue_last_hidden", 64, 2.5e-6, force_stance=True, unfreeze_last_hidden=True,
            )
            policy = self.export("stance_beta06_rescue_last_hidden", self.current)
            report = self.evaluate(
                "stance_beta06_rescue_last_hidden", policy,
                waist_pitch_rad=SIX_RAD, vx=0.0, stance_only=True,
            )
            rescue = {
                "stage": "stance_rescue",
                "target_iteration": self.current_iteration,
                "target_waist_deg": 6,
                "checkpoint": str(self.current),
                "policy_onnx": str(policy),
                "worker_diagnosis": diagnosis,
                "metrics": summarize_waist(report),
                "judgement": stance_judgement(report),
                "report": report,
            }
            stance_rows.append(rescue)
            stance_final = rescue
            write_json(self.root / "stance_progress.json", {"rows": stance_rows})
            self.write_training_curve()

        if not stance_final["judgement"]["pass"]:
            last_policy = Path(stance_final["policy_onnx"])
            retention_report = self.evaluate("stance_fail_q0_retention", last_policy, vx=0.3, views="side,overview")
            retention = {"report": retention_report, "judgement": retention_judgement(retention_report, q0_baseline)}
            result = self.finalize(
                "FAIL_STANCE", stance_rows, [], q0_baseline, retention,
                best_checkpoint=self.current, best_policy=last_policy,
                a2=None, upper_classification="SKIPPED_A1_STANCE_FAIL",
            )
            return result

        velocity_rows = []
        for velocity, target_iteration in ((0.1, 70), (0.2, 100), (0.3, 130)):
            self.current, worker_result, diagnosis = self.train_chunk(
                f"velocity_{velocity:.1f}_iter{target_iteration:03d}", target_iteration, 5.0e-6,
            )
            policy = self.export(f"velocity_{velocity:.1f}_iter{target_iteration:03d}", self.current)
            report = self.evaluate(
                f"velocity_{velocity:.1f}_iter{target_iteration:03d}", policy,
                waist_pitch_rad=SIX_RAD, vx=velocity,
            )
            row = {
                "stage": "velocity",
                "velocity_mps": velocity,
                "target_iteration": target_iteration,
                "checkpoint": str(self.current),
                "policy_onnx": str(policy),
                "worker_diagnosis": diagnosis,
                "metrics": summarize_waist(report),
                "judgement": velocity_judgement(report, q0_baseline),
                "report": report,
            }
            velocity_rows.append(row)
            write_json(self.root / "velocity_progress.json", {"rows": velocity_rows})
            self.write_training_curve()
            if not row["judgement"]["pass"]:
                break

        final_policy = Path(velocity_rows[-1]["policy_onnx"]) if velocity_rows else Path(stance_final["policy_onnx"])
        final_checkpoint = Path(velocity_rows[-1]["checkpoint"]) if velocity_rows else Path(stance_final["checkpoint"])
        retention_report = self.evaluate("best_q0_retention", final_policy, vx=0.3, views="side,overview")
        retention = {"report": retention_report, "judgement": retention_judgement(retention_report, q0_baseline)}
        all_velocity_pass = len(velocity_rows) == 3 and all(row["judgement"]["pass"] for row in velocity_rows)
        a1_pass = bool(all_velocity_pass and retention["judgement"]["pass"])
        if not a1_pass:
            status = "FAIL_FORGETTING" if all_velocity_pass and not retention["judgement"]["pass"] else "FAIL_VELOCITY"
            result = self.finalize(status, stance_rows, velocity_rows, q0_baseline, retention, final_checkpoint, final_policy, None, "SKIPPED_A1_NOT_PASS")
            return result

        promoted = self.root / "artifacts" / "A1D_best.onnx"
        shutil.copy2(final_policy, promoted)
        a2_normal = self.evaluate(
            "A2_diagnostic_normal_residual", promoted, posture_id="Z074_BETA06", waist_pitch_rad=SIX_RAD,
            vx=0.0, vy=0.0, wz=0.0, forensic=True, views="side,overview",
        )
        a2_zero = self.evaluate(
            "A2_diagnostic_zero_upper_residual", promoted, posture_id="Z074_BETA06", waist_pitch_rad=SIX_RAD,
            vx=0.0, vy=0.0, wz=0.0, forensic=True, zero_upper_residual=True, views="side,overview",
        )
        a2 = self.a2_residual_analysis(a2_normal, a2_zero)
        write_json(self.root / "a2_residual_diagnostic.json", a2)
        result = self.finalize("PASS", stance_rows, velocity_rows, q0_baseline, retention, final_checkpoint, promoted, a2, a2["UPPER_FAILURE_CLASSIFICATION"])
        return result

    def finalize(self, status: str, stance_rows: list, velocity_rows: list, baseline: dict, retention: dict | None, best_checkpoint: Path | None, best_policy: Path | None, a2: dict | None, upper_classification: str) -> dict:
        self.write_training_curve()
        result = {
            "RUN_ROOT": str(self.root),
            "campaign": "STAGE_A1D_TRUE_LEAN_VELOCITY_CURRICULUM",
            "TRAINABLE_BASE": json.loads((self.root / "provenance.json").read_text()),
            "training_wall_clock_s": time.time() - self.start,
            "training_ppo_wall_clock_s": min(time.time(), self.ppo_stop) - self.start,
            "iterations_completed": self.current_iteration,
            "six_degree_stance": stance_rows[-1] if stance_rows else None,
            "stance_progression": stance_rows,
            "velocity_progression": velocity_rows,
            "q0_baseline": baseline,
            "q0_retention": retention,
            "best_checkpoint": str(best_checkpoint) if best_checkpoint else None,
            "best_onnx": str(best_policy) if best_policy else None,
            "training_curve": {
                "json": str(self.root / "training_curve.json"),
                "csv": str(self.root / "training_curve.csv"),
                "png": str(self.root / "training_curve.png") if (self.root / "training_curve.png").is_file() else None,
            },
            "videos": {
                "all_evaluation_videos": str(self.root / "eval"),
                "stance": [row["metrics"] for row in stance_rows],
                "velocity": [row["metrics"] for row in velocity_rows],
                "q0_retention": nested(retention or {}, "report", "videos", default={}),
                "a2": {
                    "normal": nested(a2 or {}, "normal_residual_actor_A", default={}),
                    "zero_upper_residual": nested(a2 or {}, "zero_upper_residual_diagnostic_B", default={}),
                },
            },
            "reward_and_update_contract": {
                "upper_actor": "frozen throughout A1D",
                "lower_update_rows": ["left_hip_pitch_joint", "right_hip_pitch_joint", "left_knee_joint", "right_knee_joint", "left_ankle_pitch_joint", "right_ankle_pitch_joint", "waist_pitch_joint"],
                "teacher": "exact recovered lower actor; strong non-sagittal residual regularization",
                "command_relative_torso_pitch": True,
                "tracking_waist_tapping_scale": 2.0,
                "official_stance_waist_scale": 3.0,
                "other_rewards": "official FALCON terms retained; no palm auxiliary, force, box, contact, or new complex reward",
            },
            "A1_TRUE_LEAN_STATUS": status,
            "UPPER_FAILURE_CLASSIFICATION": upper_classification,
            "A2_residual_diagnostic": a2,
            "next_step": "STOP_AFTER_A1D_AND_A2_DIAGNOSTIC; no A2 training, box, attach, force, or push",
        }
        write_json(self.root / "final_result.json", result)
        self.status(status, final_result=str(self.root / "final_result.json"))
        return result


def main() -> int:
    parser = argparse.ArgumentParser()
    default_root = Path("/root/autodl-tmp/robotics/runs") / ("stage_a1d_true_lean_velocity_curriculum_" + datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"))
    parser.add_argument("--run-root", type=Path, default=default_root)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--max-hours", type=float, default=3.0)
    parser.add_argument("--ppo-minutes", type=float, default=150.0)
    args = parser.parse_args()
    campaign = Campaign(args)
    try:
        result = campaign.run()
    except Exception as exc:
        campaign.cleanup_sessions()
        result = {
            "RUN_ROOT": str(campaign.root),
            "campaign": "STAGE_A1D_TRUE_LEAN_VELOCITY_CURRICULUM",
            "A1_TRUE_LEAN_STATUS": "BLOCKED_TRAINING_STACK",
            "UPPER_FAILURE_CLASSIFICATION": "NOT_REACHED",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": __import__("traceback").format_exc(),
            "training_wall_clock_s": time.time() - campaign.start,
        }
        write_json(campaign.root / "final_result.json", result)
        campaign.status("BLOCKED_TRAINING_STACK", final_result=str(campaign.root / "final_result.json"), error=result["error"])
    finally:
        campaign.cleanup_sessions()
    print(json.dumps(clean(result), indent=2), flush=True)
    return 0 if result.get("A1_TRUE_LEAN_STATUS") in {"PASS", "FAIL_STANCE", "FAIL_VELOCITY", "FAIL_FORGETTING"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
