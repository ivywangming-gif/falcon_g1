#!/usr/bin/env python3
"""Bounded Stage-A1B torso-pitch workspace campaign.

The campaign starts from the exact actors recovered from the frozen official
FALCON ONNX.  It trains only the lower actor with q0 upper references, keeps
the official 575->29 contract, and stops after the torso-workspace evaluation.
No box, contact, force, IK, or A2 phase is instantiated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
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
    "/root/autodl-tmp/robotics/runs/"
    "stage_a0_final_pushing_posture_selection_20260809_063251/"
    "stage_a0_final_pushing_posture_selection.json"
)
OFFICIAL_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
FALCON_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
ACTOR_ITERATIONS = (25, 50, 75, 100, 125, 150)
BETA_RAD = {beta: math.radians(beta) for beta in (4, 6, 8)}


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


def load_static_geometry() -> dict[int, dict]:
    source = json.loads(POSTURE_SOURCE.read_text())
    entries = {}
    for item in source.get("ranked_candidates", []):
        candidate = item.get("candidate", item)
        if isinstance(candidate, dict) and candidate.get("candidate_id"):
            entries[candidate["candidate_id"]] = candidate
    result = {}
    for beta in (4, 6, 8):
        candidate = None
        candidate_id = None
        for prefix in ("Z070_BETA", "Z074_BETA", "Z072_BETA"):
            candidate_id = f"{prefix}{beta:02d}"
            candidate = entries.get(candidate_id)
            if candidate is not None:
                break
        if candidate is None:
            result[beta] = {"status": "MISSING_STATIC_PROVENANCE", "candidate_id": candidate_id}
            continue
        fk = candidate.get("pinocchio_physical_palm_fk", {})
        sides = {side: fk.get(side, {}) for side in ("left", "right")}
        elbow = [float(sides[side]["elbow_geometric_angle_deg"]) for side in sides]
        rho = [float(sides[side]["rho_extend"]) for side in sides]
        patch_top = [float(sides[side]["palm_patch_top_z_m"]) for side in sides]
        patch_bottom = [float(sides[side]["palm_patch_bottom_z_m"]) for side in sides]
        force = candidate.get("force_audit", {}).get("per_hand", {})
        capacity = [float(force[side]["F_back_reaction_capacity_N"]) for side in sides if side in force]
        result[beta] = {
            "status": "PASS" if candidate.get("joint_limits_pass") and candidate.get("self_collision_pass") else "FAIL",
            "candidate_id": candidate["candidate_id"],
            "target_z_m": float(candidate.get("target_z_m", 0.70)),
            "joint_limits_pass": bool(candidate.get("joint_limits_pass")),
            "self_collision_pass": bool(candidate.get("self_collision_pass")),
            "joint_limit_margin_min_rad": float(candidate.get("joint_limit_margin_min_rad", float("nan"))),
            "elbow_angle_deg_left_right": elbow,
            "elbow_angle_max_deg": max(elbow),
            "rho_extend_left_right": rho,
            "rho_extend_max": max(rho),
            "palm_patch_top_z_left_right_m": patch_top,
            "palm_patch_bottom_z_left_right_m": patch_bottom,
            "future_box_top_clearance_min_m": min(0.80 - value for value in patch_top),
            "force_capacity_min_N": min(capacity) if capacity else None,
            "wrist_forearm_clearance_m": None,
            "support_margin_m": None,
            "geometry_note": "Existing Stage-A0 JSON has no independent wrist/forearm clearance scalar; no value is inferred.",
            "source": str(POSTURE_SOURCE),
        }
    return result


def flatten_evaluation(item: dict) -> dict:
    report = item["report"]
    relative = item["judgement"]["relative"]
    waist = nested(report, "waist_tracking", default={})
    displacement = nested(report, "displacement", default={})
    root = nested(report, "root_tracking", default={})
    pushing = nested(report, "pushing_geometry", default={})
    gate = item["judgement"]["gate"]
    return {
        "checkpoint_iteration": item["checkpoint_iteration"],
        "beta_deg": item["beta_deg"],
        "actual_waist_pitch_deg": math.degrees(float(waist.get("actual_rad_median", float("nan")))) if waist.get("actual_rad_median") is not None else None,
        "E_waist_rad": waist.get("E_waist_pitch_rad"),
        "delta_x_m": displacement.get("delta_x_m"),
        "delta_y_m": displacement.get("delta_y_m"),
        "delta_yaw_rad": displacement.get("delta_yaw_rad"),
        "E_vx": root.get("E_vx"),
        "E_vy": root.get("E_vy"),
        "E_wz": root.get("E_wz"),
        "E_root": root.get("E_root"),
        "e_push_line_m": pushing.get("e_push_line_m"),
        "Rx": relative.get("Rx"),
        "Rroot": relative.get("Rroot"),
        "Rline": relative.get("Rline"),
        "fall": report.get("fall"),
        "nonfoot_contact": nested(report, "unexpected_nonfoot_contact_over5N", "present", default=None),
        "gate_pass": item["judgement"]["pass"],
        "gate_reason": ";".join(name for name, passed in gate.items() if not passed) or "PASS",
        "video_side": nested(report, "videos", "side", "path"),
        "video_overview": nested(report, "videos", "overview", "path"),
        "report_path": item.get("report_path"),
    }


def locomotion_judgement(report: dict, baseline: dict) -> dict:
    dx = nested(report, "displacement", "delta_x_m")
    line = nested(report, "pushing_geometry", "e_push_line_m")
    root_error = nested(report, "root_tracking", "E_root")
    relative = {
        "Rx": ratio(dx, nested(baseline, "displacement", "delta_x_m")),
        "Rroot": ratio(root_error, nested(baseline, "root_tracking", "E_root")),
        "Rline": ratio(line, nested(baseline, "pushing_geometry", "e_push_line_m")),
    }
    gate = {
        "Rx_ge_0.90": relative["Rx"] is not None and relative["Rx"] >= 0.90,
        "Rroot_le_1.25": relative["Rroot"] is not None and relative["Rroot"] <= 1.25,
        "Rline_le_1.25": relative["Rline"] is not None and relative["Rline"] <= 1.25,
        "no_fall": not bool(report.get("fall")),
        "no_unexpected_nonfoot_contact": not bool(nested(report, "unexpected_nonfoot_contact_over5N", "present", default=False)),
    }
    return {"relative": relative, "gate": gate, "pass": bool(all(gate.values()))}


def retention_judgement(report: dict, baseline: dict) -> dict:
    values = {
        "Retain_forward": ratio(nested(report, "displacement", "delta_x_m"), nested(baseline, "displacement", "delta_x_m")),
        "Retain_root": ratio(nested(report, "root_tracking", "E_root"), nested(baseline, "root_tracking", "E_root")),
        "Retain_line": ratio(nested(report, "pushing_geometry", "e_push_line_m"), nested(baseline, "pushing_geometry", "e_push_line_m")),
        "no_fall": not bool(report.get("fall")),
        "no_unexpected_nonfoot_contact": not bool(nested(report, "unexpected_nonfoot_contact_over5N", "present", default=False)),
    }
    values["pass"] = bool(
        values["Retain_forward"] is not None and values["Retain_forward"] >= 0.95
        and values["Retain_root"] is not None and values["Retain_root"] <= 1.15
        and values["Retain_line"] is not None and values["Retain_line"] <= 1.25
        and values["no_fall"] and values["no_unexpected_nonfoot_contact"]
    )
    return values


class Campaign:
    def __init__(self, args):
        self.args = args
        self.start = time.time()
        self.ppo_stop = self.start + 150.0 * 60.0
        self.deadline = self.start + 180.0 * 60.0
        self.root = args.run_root.resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.active: set[int] = set()
        self.records = {"workers": [], "exports": [], "evaluations": [], "events": []}
        self.all_stats: list[dict] = []
        self.static_geometry = load_static_geometry()
        self._write_watchdog()
        signal.signal(signal.SIGTERM, self._signal_stop)
        signal.signal(signal.SIGINT, self._signal_stop)

    def _write_watchdog(self):
        write_json(self.root / "watchdog.json", {
            "campaign": "STAGE_A1B_TRAIN_TORSO_WORKSPACE",
            "start_unix_s": self.start,
            "ppo_stop_unix_s": self.ppo_stop,
            "hard_stop_unix_s": self.deadline,
            "ppo_budget_s": 150.0 * 60.0,
            "total_budget_s": 180.0 * 60.0,
            "max_actor_iterations": 150,
            "tmux_required": True,
        })

    def _write_status(self, status: str, **extra):
        write_json(self.root / "campaign_status.json", {"status": status, "elapsed_s": time.time() - self.start, **extra})

    def _signal_stop(self, signum, _frame):
        self.records["events"].append({"event": "signal", "signal": int(signum), "time": time.time()})
        for pid in list(self.active):
            try:
                os.killpg(pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        self._write_status("STOPPED_BY_SIGNAL")
        raise SystemExit(128 + signum)

    def command(self, label: str, command: list[str], timeout_s: float, allow_nonzero: bool = False) -> int:
        if time.time() >= self.deadline:
            raise RuntimeError("CAMPAIGN_HARD_WATCHDOG_EXPIRED")
        command_dir = self.root / "commands"
        command_dir.mkdir(parents=True, exist_ok=True)
        log_path = command_dir / f"{label}.log"
        started = time.time()
        write_json(command_dir / f"{label}.json", {"label": label, "argv": command, "started_unix_s": started})
        with log_path.open("w") as log:
            process = subprocess.Popen(command, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            self.active.add(process.pid)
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
                    self.active.discard(process.pid)
                    raise RuntimeError(f"COMMAND_TIMEOUT:{label}")
                time.sleep(1.0)
            returncode = int(process.returncode)
            self.active.discard(process.pid)
        record = {"label": label, "argv": command, "returncode": returncode, "log": str(log_path), "elapsed_s": time.time() - started}
        self.records["events"].append(record)
        write_json(command_dir / f"{label}.json", record)
        write_json(self.root / "campaign_records.json", self.records)
        if returncode != 0 and not allow_nonzero:
            raise RuntimeError(f"COMMAND_FAILED:{label}:rc={returncode}")
        return returncode

    def prepare(self):
        if sha256(OFFICIAL_ONNX) != OFFICIAL_SHA:
            raise RuntimeError("FROZEN_OFFICIAL_ONNX_SHA_MISMATCH")
        if not FROZEN_USD.is_file() or not POSTURE_SOURCE.is_file():
            raise RuntimeError("FROZEN_USD_OR_POSTURE_SOURCE_MISSING")
        artifact_root = self.root / "artifacts"
        artifact_root.mkdir(parents=True, exist_ok=True)
        names = ("lower_actor_recovered.pt", "upper_actor_recovered.pt", "actor_recovery_manifest.json", "bootstrap_actor.onnx")
        for name in names:
            source = SOURCE_ARTIFACTS / name
            if not source.is_file():
                raise RuntimeError(f"EXACT_RECOVERED_ARTIFACT_MISSING:{source}")
            shutil.copy2(source, artifact_root / name)
        write_json(self.root / "static_geometry_provenance.json", self.static_geometry)
        write_json(self.root / "provenance.json", {
            "campaign": "STAGE_A1B_TRAIN_TORSO_WORKSPACE",
            "official_onnx": str(OFFICIAL_ONNX),
            "official_onnx_sha256": sha256(OFFICIAL_ONNX),
            "falcon_commit": FALCON_COMMIT,
            "source_campaign": str(SOURCE_CAMPAIGN),
            "exact_recovered_artifacts": {
                name: {"path": str(SOURCE_ARTIFACTS / name), "sha256": sha256(SOURCE_ARTIFACTS / name)}
                for name in names
            },
            "frozen_usd": {"path": str(FROZEN_USD), "sha256": sha256(FROZEN_USD)},
            "contract": {"actor_obs": 575, "action": 29, "lower": 15, "upper": 14, "box": False, "contact": False, "force": False},
            "actor_phase": {"upper_actor": "frozen", "lower_actor": "updated", "max_iterations": 150, "checkpoint_interval": 25},
            "distribution": {"adaptation": 0.60, "original_default_anchor": 0.40, "anchor_split": "0.20 native + 0.20 q0/vx=.3"},
            "reward_modifications": {
                "tracking_waist_dofs_tapping": {"official_scale": 0.5, "A1B_scale": 2.0},
                "penalty_torso_orientation": {
                    "official": "abs(projected_gravity_torso[:2])",
                    "A1B": "abs(wrap(torso_Euler_pitch - command_pitch)) + abs(wrap(torso_Euler_roll))",
                    "scale": -1.0,
                },
                "other_terms": "official FALCON reward terms retained; no physical-palm auxiliary, box, contact, force, or new complex reward",
            },
            "prior_a1_result": "INVALID_PENDING_TARGET_INJECTION_AUDIT; not used as initialization",
        })
        self._write_status("PREPARED")

    def launch_worker(self, label: str, mode: str, iterations: int, curriculum_start: int,
                      actor_mode: str, resume: Path | None, lower_lr: float,
                      logical_start: int | None = None) -> tuple[Path | None, dict]:
        if time.time() >= self.ppo_stop:
            raise RuntimeError("PPO_STOP_DEADLINE_REACHED")
        command = [
            sys.executable, str(REPO / "scripts/stage_a_isaaclab_train_worker.py"),
            "--run-root", str(self.root), "--mode", mode, "--num-envs", str(self.args.num_envs),
            "--iterations", str(iterations), "--deadline-epoch", str(self.ppo_stop),
            "--campaign-start-epoch", str(self.start), "--label", label, "--seed", str(self.args.seed),
            "--anchor-total", "0.40", "--lower-actor-lr", str(lower_lr), "--upper-actor-lr", "1.0e-5",
            "--stage-mode", "A1B", "--curriculum-iteration-start", str(curriculum_start),
            "--actor-update-mode", actor_mode, "--bootstrap-artifact-root", str(self.root / "artifacts"),
        ]
        if resume is not None:
            command += ["--resume", str(resume)]
        if logical_start is not None:
            command += ["--logical-iteration-start", str(logical_start)]
        self._write_status("TRAINING", label=label, curriculum_iteration=curriculum_start, actor_mode=actor_mode)
        self.command(label, command, timeout_s=max(180.0, min(45.0 * 60.0, self.ppo_stop - time.time() + 30.0)), allow_nonzero=True)
        result_path = self.root / "training" / label / "worker_result.json"
        if not result_path.is_file():
            raise RuntimeError(f"WORKER_RESULT_MISSING:{label}")
        result = json.loads(result_path.read_text())
        self.records["workers"].append(result)
        write_json(self.root / "campaign_records.json", self.records)
        final = None
        if result.get("status") == "PASS" and result.get("final_checkpoint", {}).get("checkpoint"):
            final = Path(result["final_checkpoint"]["checkpoint"])
            if not final.is_file():
                raise RuntimeError(f"WORKER_FINAL_CHECKPOINT_MISSING:{final}")
        return final, result

    def worker_stats(self, result: dict) -> tuple[list[dict], dict]:
        path = result.get("iteration_stats")
        if not path or not Path(path).is_file():
            return [], {"finite": False, "divergent": True, "reason": "ITERATION_STATS_MISSING"}
        stats = json.loads(Path(path).read_text()).get("stats", [])
        for stat in stats:
            self.all_stats.append(stat)
        kl_values = []
        loss_values = []
        finite = True
        for stat in stats:
            finite = finite and all(bool(value) for value in stat.get("finite", {}).values())
            for key, value in stat.get("loss", {}).items():
                if isinstance(value, (float, int)) and math.isfinite(float(value)):
                    loss_values.append(abs(float(value)))
                    if key.startswith("KL"):
                        kl_values.append(abs(float(value)))
                else:
                    finite = False
        max_kl = max(kl_values, default=0.0)
        max_loss = max(loss_values, default=0.0)
        divergent = (not finite) or max_kl > 5.0 or max_loss > 1.0e8
        return stats, {"finite": finite, "divergent": divergent, "max_kl": max_kl, "max_abs_loss": max_loss,
                       "reason": "nonfinite_or_large_update" if divergent else "stable"}

    def train_chunk(self, target: int, current: Path, lower_lr: float) -> tuple[Path, dict, dict, float]:
        start = target - 25
        source = current
        lr = lower_lr
        for attempt in range(2):
            label = f"A1B_iter{target:03d}" if attempt == 0 else f"A1B_iter{target:03d}_retry_lrhalf"
            final, result = self.launch_worker(label, "train", 25, start, "lower", source, lr, logical_start=start)
            if final is None:
                diagnosis = {"finite": False, "divergent": True, "reason": result.get("error", "WORKER_FAILED")}
            else:
                _, diagnosis = self.worker_stats(result)
            if final is not None and not diagnosis["divergent"]:
                return final, result, diagnosis, lr
            self.records["events"].append({"event": "rollback_and_lower_lr", "target": target, "attempt": attempt,
                                            "from_checkpoint": str(source), "diagnosis": diagnosis, "old_lr": lr})
            write_json(self.root / "campaign_records.json", self.records)
            if attempt == 0:
                lr *= 0.5
                continue
            raise RuntimeError(f"A1B_DIVERGENCE_UNRECOVERED_ITER_{target}:{diagnosis}")
        raise RuntimeError(f"A1B_TRAIN_CHUNK_UNREACHABLE_{target}")

    def export(self, label: str, checkpoint: Path) -> Path:
        output = self.root / "artifacts" / "onnx" / f"{label}.onnx"
        report = self.root / "artifacts" / "onnx" / f"{label}_export.json"
        self._write_status("EXPORTING", label=label)
        self.command(
            f"export_{label}",
            [sys.executable, str(REPO / "scripts/stage_a_checkpoint_export.py"), "--checkpoint", str(checkpoint), "--output", str(output), "--report", str(report)],
            timeout_s=300.0,
        )
        export_report = json.loads(report.read_text())
        self.records["exports"].append(export_report)
        write_json(self.root / "campaign_records.json", self.records)
        if export_report.get("status") != "PASS":
            raise RuntimeError(f"EXPORT_NUMERIC_CONTRACT_FAILED:{label}")
        return output

    def evaluate(self, label: str, policy: Path, beta: int | None, views: str) -> dict:
        eval_root = self.root / "eval" / label
        command = [
            sys.executable, str(REPO / "scripts/stage_a_no_box_evaluator.py"),
            "--run-root", str(eval_root), "--label", label, "--policy-onnx", str(policy),
            "--posture-id", "Q0", "--seed", str(self.args.seed), "--views", views,
        ]
        if beta is not None:
            command += ["--waist-pitch-rad", str(BETA_RAD[beta])]
        self._write_status("EVALUATING", label=label, beta_deg=beta)
        self.command(f"eval_{label}", command, timeout_s=420.0, allow_nonzero=True)
        report_path = eval_root / f"{label}.json"
        if not report_path.is_file():
            raise RuntimeError(f"EVALUATION_REPORT_MISSING:{label}")
        report = json.loads(report_path.read_text())
        self.records["evaluations"].append({"label": label, "path": str(report_path), "status": report.get("status"), "beta_deg": beta})
        write_json(self.root / "campaign_records.json", self.records)
        return report

    def write_training_curve(self):
        path = self.root / "training_curve.json"
        write_json(path, {"stats": self.all_stats})
        csv_path = self.root / "training_curve.csv"
        keys = sorted({key for stat in self.all_stats for key in stat.get("loss", {})})
        reward_keys = sorted({key for stat in self.all_stats for key in stat.get("reward_terms", {})})
        fields = ["iteration", "collection_s", "learn_s", "action_std_lower", "action_std_upper"] + [f"loss:{key}" for key in keys] + [f"reward:{key}" for key in reward_keys]
        with csv_path.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            for stat in self.all_stats:
                row = {"iteration": stat.get("iteration"), "collection_s": stat.get("collection_s"), "learn_s": stat.get("learn_s"),
                       "action_std_lower": nested(stat, "action_std", "lower_body"), "action_std_upper": nested(stat, "action_std", "upper_body")}
                row.update({f"loss:{key}": nested(stat, "loss", key) for key in keys})
                row.update({f"reward:{key}": nested(stat, "reward_terms", key) for key in reward_keys})
                writer.writerow(row)
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            x = [stat.get("iteration") for stat in self.all_stats]
            fig, axes = plt.subplots(3, 1, figsize=(10, 10), sharex=True)
            for key in ("tracking_lin_vel_x", "tracking_lin_vel_y", "tracking_ang_vel", "tracking_waist_dofs_tapping", "penalty_torso_orientation"):
                y = [nested(stat, "reward_terms", key) for stat in self.all_stats]
                if any(value is not None for value in y):
                    axes[0].plot(x, y, label=key)
            for key in ("KL_lower_body", "KL_upper_body", "Surrogate_lower_body", "Value_lower_body"):
                y = [nested(stat, "loss", key) for stat in self.all_stats]
                if any(value is not None for value in y):
                    axes[1].plot(x, y, label=key)
            y = [nested(stat, "command_summary", "max_rad") for stat in self.all_stats]
            axes[2].plot(x, y, label="custom waist command max")
            for axis, title in zip(axes, ("Reward terms", "PPO diagnostics", "A1B command")):
                axis.set_title(title); axis.grid(True, alpha=0.25); axis.legend(loc="best", fontsize=7)
            axes[-1].set_xlabel("logical actor iteration")
            fig.tight_layout(); fig.savefig(self.root / "training_curve.png", dpi=140); plt.close(fig)
        except Exception as exc:
            write_json(self.root / "training_curve_plot_error.json", {"error": f"{type(exc).__name__}: {exc}"})

    def run(self) -> dict:
        self.prepare()
        warmup, warmup_result = self.launch_worker("critic_warmup", "warmup", 5, 0, "none", None, 5.0e-6)
        if warmup is None:
            raise RuntimeError(f"FRESH_CRITIC_WARMUP_FAILED:{warmup_result.get('error')}")
        self.worker_stats(warmup_result)
        current = warmup
        q0_baseline = self.evaluate("reference_q0", self.root / "artifacts/bootstrap_actor.onnx", None, "overview")
        evaluations = []
        training_records = []
        lower_lr = 5.0e-6
        for target in ACTOR_ITERATIONS:
            if time.time() >= self.ppo_stop:
                break
            current, worker_result, diagnosis, lower_lr = self.train_chunk(target, current, lower_lr)
            policy = self.export(f"A1B_iter{target:03d}", current)
            q0_monitor = self.evaluate(f"A1B_iter{target:03d}_q0_monitor", policy, None, "overview")
            training_records.append({"iteration": target, "checkpoint": str(current), "policy": str(policy), "worker_diagnosis": diagnosis,
                                     "q0_monitor": {"path": str(self.root / "eval" / f"A1B_iter{target:03d}_q0_monitor" / f"A1B_iter{target:03d}_q0_monitor.json"),
                                                    "judgement": retention_judgement(q0_monitor, q0_baseline)}})
            for beta in (4, 6, 8):
                label = f"A1B_iter{target:03d}_beta{beta:02d}"
                report = self.evaluate(label, policy, beta, "side,overview")
                item = {
                    "checkpoint_iteration": target, "beta_deg": beta, "checkpoint": str(current), "policy_onnx": str(policy),
                    "report_path": str(self.root / "eval" / label / f"{label}.json"), "report": report,
                    "judgement": locomotion_judgement(report, q0_baseline), "static_geometry": self.static_geometry.get(beta, {}),
                }
                evaluations.append(item)
            write_json(self.root / "progress.json", {"training": training_records, "evaluations": [flatten_evaluation(item) for item in evaluations]})
            self.write_training_curve()
        if not evaluations:
            raise RuntimeError("NO_A1B_BETA_EVALUATIONS_COMPLETED")
        passers = [item for item in evaluations if item["judgement"]["pass"]]
        passers.sort(key=lambda item: (-int(item["beta_deg"]), -int(item["checkpoint_iteration"]), float(item["judgement"]["relative"].get("Rline") or 1.0e9)))
        selected = passers[0] if passers else None
        retention = None
        retention_report_path = None
        selected_checkpoint = None
        selected_policy = None
        status = "FAIL"
        if selected is not None:
            selected_checkpoint = Path(selected["checkpoint"])
            selected_policy = Path(selected["policy_onnx"])
            selected_report = self.evaluate(f"selected_beta{selected['beta_deg']:02d}", selected_policy, selected["beta_deg"], "side,overview")
            # The beta rollout above is reused for metrics; this extra run is
            # the required selected-policy q0 retention evidence.
            retained = self.evaluate("selected_q0_retention", selected_policy, None, "side,overview")
            retention_report_path = str(self.root / "eval/selected_q0_retention/selected_q0_retention.json")
            retention = {"report": retained, "judgement": retention_judgement(retained, q0_baseline), "report_path": retention_report_path}
            status = "PASS" if retention["judgement"]["pass"] else "FAIL_FORGETTING"
            selected["selected_beta_rerun_report_path"] = str(self.root / "eval" / f"selected_beta{selected['beta_deg']:02d}" / f"selected_beta{selected['beta_deg']:02d}.json")
            promoted = self.root / "artifacts" / "A1B_selected_beta.onnx"
            shutil.copy2(selected_policy, promoted)
            selected_policy = promoted
        self.write_training_curve()
        result = {
            "run_root": str(self.root),
            "status": status,
            "A1B_STATUS": status,
            "selected_beta": selected["beta_deg"] if selected else None,
            "selected_checkpoint": str(selected_checkpoint) if selected_checkpoint else None,
            "selected_policy_onnx": str(selected_policy) if selected_policy else None,
            "q0_baseline": {"path": str(self.root / "eval/reference_q0/reference_q0.json"), "report": q0_baseline},
            "q0_retention": retention,
            "training": training_records,
            "evaluations": [flatten_evaluation(item) for item in evaluations],
            "evaluation_records": evaluations,
            "static_geometry": self.static_geometry,
            "training_wall_clock_s": time.time() - self.start,
            "actor_iterations_completed": max((item["iteration"] for item in training_records), default=0),
            "reward_modifications": {
                "tracking_waist_dofs_tapping": {"official_scale": 0.5, "A1B_scale": 2.0},
                "penalty_torso_orientation": "abs(wrap(torso Euler pitch - commanded pitch)) + abs(wrap(torso roll))",
                "unchanged": "official vx/vy/yaw, stability, torque, action-rate and remaining reward terms; no auxiliary reward",
            },
            "videos": {
                "beta_video_root": str(self.root / "eval"),
                "selected_video_root": str(self.root / "eval/selected_q0_retention") if selected else None,
            },
            "next_step": "A2 is not started by this campaign; beta selection is provisional for the next user-approved phase.",
        }
        write_json(self.root / "final_result.json", result)
        self._write_status(status, final_result=str(self.root / "final_result.json"))
        return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--num-envs", type=int, default=512)
    parser.add_argument("--seed", type=int, default=35)
    args = parser.parse_args()
    campaign = Campaign(args)
    try:
        result = campaign.run()
    except Exception as exc:
        result = {"run_root": str(campaign.root), "A1B_STATUS": "BLOCKED_TRAINING_STACK", "status": "BLOCKED_TRAINING_STACK",
                  "error": f"{type(exc).__name__}: {exc}", "training_wall_clock_s": time.time() - campaign.start}
        write_json(campaign.root / "final_result.json", result)
        campaign._write_status(result["status"], final_result=str(campaign.root / "final_result.json"), error=result["error"])
        print(json.dumps(clean(result), indent=2), flush=True)
        return 1
    print(json.dumps(clean(result), indent=2), flush=True)
    return 0 if result.get("status") in {"PASS", "FAIL", "FAIL_FORGETTING"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
