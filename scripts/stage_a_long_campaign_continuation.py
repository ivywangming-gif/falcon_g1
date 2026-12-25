#!/usr/bin/env python3
"""Resume the long Stage-A campaign after the original Phase 1-3 driver.

This file is intentionally a state-machine continuation.  It never creates a
box/contact task and only invokes the existing no-box evaluator and bounded
IsaacLab worker.  All paths and deadlines are recovered from campaign_state.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

import stage_a_long_campaign as base


REPO = base.REPO
PYTHON = base.PYTHON
SOURCE_ARTIFACTS = base.SOURCE_ARTIFACTS
TRAIN_WORKER = REPO / "scripts/stage_a_isaaclab_train_worker.py"
EVALUATOR = REPO / "scripts/stage_a_no_box_evaluator.py"
EXPORTER = REPO / "scripts/stage_a_checkpoint_export.py"
POSTURE_SOURCE = Path(
    "/root/autodl-tmp/robotics/runs/stage_a0_final_pushing_posture_selection_20260809_063251/"
    "stage_a0_final_pushing_posture_selection.json"
)

ORIGINAL_Q0 = {
    "delta_x_m": 1.0986912251,
    "E_root": 0.2194904762,
    "e_push_line_m": 0.1780784575,
}
BETAS = (4, 6, 8)
POSTURE_FOR_BETA = {4: "Z074_BETA04", 6: "Z074_BETA06", 8: "Z074_BETA08"}
WAIST_RAD = {degree: math.radians(degree) for degree in BETAS}


def load_json(path: Path, default=None):
    if not path.is_file():
        return default
    return json.loads(path.read_text())


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(base.safe(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


class ResumeCampaign(base.Campaign):
    """Campaign facade that preserves the original wall-clock contract."""

    def __init__(self, run_root: Path):
        self.run_root = run_root.resolve()
        self.state_path = self.run_root / "campaign_state.json"
        self.timeline_path = self.run_root / "campaign_timeline.csv"
        if not self.state_path.is_file():
            raise RuntimeError(f"CAMPAIGN_STATE_MISSING:{self.state_path}")
        self.state = load_json(self.state_path)
        self.start = float(self.state["start_unix_s"])
        self.max_s = float(self.state["max_wall_clock_s"])
        self.stop_training = float(self.state["training_stop_unix_s"])
        self.hard_deadline = float(self.state["hard_deadline_unix_s"])
        for name in ("commands", "eval", "checkpoints", "artifacts", "videos"):
            (self.run_root / name).mkdir(parents=True, exist_ok=True)
        for number in range(4, 8):
            (self.run_root / f"phase_{number}").mkdir(parents=True, exist_ok=True)

    def refresh(self) -> dict:
        latest = load_json(self.state_path)
        if latest is not None:
            self.state = latest
        return self.state

    def set_campaign_status(self, status: str, next_branch: str | None = None) -> None:
        self.state["status"] = status
        if next_branch is not None:
            self.state["next_branch"] = next_branch
        self._write_state()


def phase_already_done(campaign: ResumeCampaign, number: int) -> bool:
    campaign.refresh()
    return str(number) in campaign.state.get("phases", {})


def worker(
    campaign: ResumeCampaign,
    label: str,
    *,
    mode: str,
    iterations: int,
    stage_mode: str,
    actor_update_mode: str,
    anchor_total: float,
    lower_lr: float,
    upper_lr: float,
    curriculum_start: int,
    resume: Path | None = None,
    bootstrap_root: Path | None = None,
    logical_start: int | None = None,
    unfreeze_last_hidden: bool = False,
    teacher_strong: float = 0.25,
    teacher_allowed: float = 0.02,
    a2_posture_id: str = "Z074_BETA08",
    save_iterations: str | None = None,
) -> dict:
    if time.time() >= campaign.stop_training:
        return {"status": "WATCHDOG_TRAINING_STOP", "label": label}
    argv = [
        PYTHON,
        TRAIN_WORKER,
        "--run-root", campaign.run_root,
        "--mode", mode,
        "--num-envs", "512",
        "--iterations", str(int(iterations)),
        "--deadline-epoch", str(campaign.stop_training),
        "--campaign-start-epoch", str(campaign.start),
        "--label", label,
        "--seed", str(9200 + int(curriculum_start)),
        "--anchor-total", str(anchor_total),
        "--lower-actor-lr", str(lower_lr),
        "--upper-actor-lr", str(upper_lr),
        "--stage-mode", stage_mode,
        "--curriculum-iteration-start", str(int(curriculum_start)),
        "--actor-update-mode", actor_update_mode,
        "--lower-update-contract", "sagittal",
        "--teacher-lower-path", SOURCE_ARTIFACTS / "lower_actor_recovered.pt",
        "--teacher-strong-weight", str(teacher_strong),
        "--teacher-allowed-weight", str(teacher_allowed),
        "--a2-posture-id", a2_posture_id,
    ]
    if unfreeze_last_hidden:
        argv.append("--unfreeze-last-hidden")
    if resume is not None:
        argv += ["--resume", resume]
    if bootstrap_root is not None:
        argv += ["--bootstrap-artifact-root", bootstrap_root]
    if logical_start is not None:
        argv += ["--logical-iteration-start", str(int(logical_start))]
    if save_iterations:
        argv += ["--save-iterations", save_iterations]
    record = campaign.child(label, argv, timeout_s=2400.0, allow_fail=True)
    result_path = campaign.run_root / "training" / label / "worker_result.json"
    result = load_json(result_path, {"status": "FAIL", "error": "WORKER_RESULT_MISSING"})
    result["command_record"] = record
    write_json(campaign.run_root / "training" / label / "worker_result_with_command.json", result)
    return result


def final_checkpoint(result: dict) -> Path | None:
    value = result.get("final_checkpoint", {})
    if isinstance(value, dict):
        path = value.get("checkpoint")
        if path and Path(path).is_file():
            return Path(path)
    return None


def export_checkpoint(campaign: ResumeCampaign, label: str, checkpoint: Path) -> dict:
    output = campaign.run_root / "artifacts" / "onnx" / f"{label}.onnx"
    report = campaign.run_root / "artifacts" / "onnx" / f"{label}.json"
    record = campaign.child(
        f"export_{label}",
        [PYTHON, EXPORTER, "--checkpoint", checkpoint, "--output", output, "--report", report],
        timeout_s=600.0,
        allow_fail=True,
    )
    payload = load_json(report, {"status": "FAIL", "error": "EXPORT_REPORT_MISSING"})
    payload["command_record"] = record
    write_json(report, payload)
    return payload


def evaluate(
    campaign: ResumeCampaign,
    label: str,
    policy: Path,
    *,
    beta: int = 0,
    posture_id: str = "Q0",
    seed: int,
    views: str = "",
    no_video: bool = True,
) -> dict:
    root = campaign.run_root / "eval" / label
    argv = [
        PYTHON, EVALUATOR,
        "--run-root", root,
        "--label", label,
        "--policy-onnx", policy,
        "--posture-id", posture_id,
        "--waist-pitch-rad", str(WAIST_RAD.get(beta, 0.0)),
        "--seed", str(seed),
    ]
    if no_video:
        argv.append("--no-video")
    else:
        argv += ["--views", views or "overview,side,front"]
    argv.append("--allow-partial-report")
    record = campaign.child(f"eval_{label}", argv, timeout_s=600.0, allow_fail=True)
    payload = load_json(root / f"{label}.json", {"status": "FAIL", "error": "EVAL_REPORT_MISSING"})
    payload["command_record"] = record
    return payload


def relative(report: dict, baseline: dict | None = None) -> dict:
    baseline = baseline or {}
    displacement = report.get("displacement", {})
    root = report.get("root_tracking", {})
    geometry = report.get("pushing_geometry", {})
    dx = float(displacement.get("delta_x_m", 0.0))
    eroot = float(root.get("E_root", 0.0))
    line = float(geometry.get("e_push_line_m", 0.0))
    bdx = float(baseline.get("displacement", {}).get("delta_x_m", ORIGINAL_Q0["delta_x_m"]))
    beroot = float(baseline.get("root_tracking", {}).get("E_root", ORIGINAL_Q0["E_root"]))
    bline = float(baseline.get("pushing_geometry", {}).get("e_push_line_m", ORIGINAL_Q0["e_push_line_m"]))
    return {
        "Rx": dx / bdx if abs(bdx) > 1.0e-9 else None,
        "Rroot": eroot / beroot if abs(beroot) > 1.0e-9 else None,
        "Rline": line / bline if abs(bline) > 1.0e-9 else None,
        "baseline": {"delta_x_m": bdx, "E_root": beroot, "e_push_line_m": bline},
    }


def locomotion_gate(report: dict, baseline: dict | None = None) -> dict:
    ratios = relative(report, baseline)
    contact = bool(report.get("unexpected_nonfoot_contact_over5N", {}).get("present", False))
    gate = {
        "valid_walk_window": bool(report.get("walk_window", {}).get("valid", True)),
        "no_fall": not bool(report.get("fall", True)),
        "no_nonfoot_contact": not contact,
        "Rx_ge_0.90": ratios["Rx"] is not None and ratios["Rx"] >= 0.90,
        "Rroot_le_1.25": ratios["Rroot"] is not None and ratios["Rroot"] <= 1.25,
        "Rline_le_1.25": ratios["Rline"] is not None and ratios["Rline"] <= 1.25,
    }
    return {"gate": gate, "pass": all(gate.values()), "ratios": ratios}


def load_static_candidates() -> dict[str, dict]:
    source = load_json(POSTURE_SOURCE, {})
    result = {}
    for item in source.get("ranked_candidates", []):
        candidate = item.get("candidate", item)
        if isinstance(candidate, dict) and candidate.get("candidate_id"):
            result[candidate["candidate_id"]] = candidate
    return result


def static_geometry(candidate_id: str, candidates: dict[str, dict]) -> dict:
    candidate = candidates.get(candidate_id, {})
    fk = candidate.get("pinocchio_physical_palm_fk", {})
    elbows = [float(fk[side].get("elbow_geometric_angle_deg")) for side in ("left", "right") if side in fk]
    rho = [float(fk[side].get("rho_extend")) for side in ("left", "right") if side in fk]
    clearances = [0.80 - float(fk[side].get("palm_patch_top_z_m")) for side in ("left", "right") if side in fk]
    return {
        "candidate_id": candidate_id,
        "elbow_angle_deg": elbows,
        "rho_extend": rho,
        "palm_top_clearance_m": clearances,
        "joint_limits_pass": candidate.get("joint_limits_pass"),
        "self_collision_pass": candidate.get("self_collision_pass"),
        "jacobian": candidate.get("jacobian", {}).get("combined", {}),
        "source": str(POSTURE_SOURCE),
    }


def phase4(campaign: ResumeCampaign) -> dict:
    if phase_already_done(campaign, 4):
        return campaign.state["phases"]["4"].get("OBSERVED", {})
    campaign.set_campaign_status("PHASE4_RUNNING", "PHASE4_CONSTRAINED_SAGITTAL_PPO")
    campaign.event("PHASE4", "START", "RUNNING", "fresh critics, constrained sagittal lower PPO")
    phase_root = campaign.run_root / "phase_4"
    phase2_root = Path(campaign.state["artifacts"]["phase2_lower"]).parent
    teacher = SOURCE_ARTIFACTS / "lower_actor_recovered.pt"
    save_set = "15,25,40,60,75"
    warmup = worker(
        campaign, "phase4_critic_warmup", mode="warmup", iterations=5,
        stage_mode="SAGITTAL", actor_update_mode="none", anchor_total=0.40,
        lower_lr=5.0e-6, upper_lr=1.0e-5, curriculum_start=0,
        bootstrap_root=phase2_root, logical_start=0, teacher_strong=0.25,
        teacher_allowed=0.02, save_iterations="5",
    )
    observed: dict = {"warmup": warmup, "checkpoints": [], "evaluations": []}
    if warmup.get("status") != "PASS":
        observed["hard_blocker"] = "TRAINING_STACK_OR_CONTRACT_SMOKE_FAILED"
        campaign.phase_analysis(
            4, {"fresh_critics": True, "upper_frozen": True, "lower_contract": "sagittal", "max_actor_iterations": 75},
            observed, "The bounded worker could not complete corrected-semantics critic warmup; no PPO branch is trustworthy.",
            "BLOCKED_TRAINING_STACK", "STOP_CAMPAIGN", "FAIL",
        )
        campaign.set_campaign_status("BLOCKED_TRAINING_STACK", "STOP_CAMPAIGN")
        return observed
    previous = final_checkpoint(warmup)
    if previous is None:
        observed["hard_blocker"] = "WARMUP_FINAL_CHECKPOINT_MISSING"
        campaign.phase_analysis(4, {"warmup_checkpoint": True}, observed, "No resumable checkpoint was emitted.", "BLOCKED_TRAINING_STACK", "STOP_CAMPAIGN", "FAIL")
        campaign.set_campaign_status("BLOCKED_TRAINING_STACK", "STOP_CAMPAIGN")
        return observed

    baseline_path = campaign.run_root / "eval" / "phase3_q0_reference" / "phase3_q0_reference.json"
    fixed_baseline = load_json(baseline_path, {})
    chunks = ((0, 15), (15, 25), (25, 40), (40, 60), (60, 75))
    for start, target in chunks:
        result = worker(
            campaign, f"phase4_sagittal_iter{target:04d}", mode="train", iterations=target - start,
            stage_mode="SAGITTAL", actor_update_mode="lower", anchor_total=0.40,
            lower_lr=5.0e-6, upper_lr=1.0e-5, curriculum_start=start,
            resume=previous, logical_start=0 if start == 0 else None,
            teacher_strong=0.25, teacher_allowed=0.02, save_iterations=save_set,
        )
        observed["checkpoints"].append({"target_iteration": target, "worker": result})
        if result.get("status") != "PASS":
            break
        previous = final_checkpoint(result)
        if previous is None:
            break
        exported = export_checkpoint(campaign, f"phase4_iter{target:04d}", previous)
        entry = {"iteration": target, "checkpoint": str(previous), "export": exported}
        if exported.get("status") == "PASS":
            policy = Path(exported["onnx"])
            beta_views = "overview,side" if target in (15, 40, 75) else ""
            beta_report = evaluate(campaign, f"phase4_iter{target:04d}_beta06", policy, beta=6, seed=9400 + target, views=beta_views, no_video=not bool(beta_views))
            q0_report = evaluate(campaign, f"phase4_iter{target:04d}_q0", policy, beta=0, seed=9500 + target, no_video=True)
            entry["beta06"] = {"report": beta_report, "gate": locomotion_gate(beta_report, q0_report)}
            entry["q0_reference"] = q0_report
            observed["evaluations"].append(entry)
        else:
            observed["evaluations"].append(entry)
    candidates = [item for item in observed["evaluations"] if item.get("beta06", {}).get("report", {}).get("status") in ("PASS", "FAIL")]
    for item in candidates:
        item["score"] = (
            float(item["beta06"]["gate"]["ratios"].get("Rx") or -10.0)
            - 0.5 * float(item["beta06"]["gate"]["ratios"].get("Rroot") or 10.0)
            - 0.5 * float(item["beta06"]["gate"]["ratios"].get("Rline") or 10.0)
            - float(item["beta06"]["report"].get("waist_tracking", {}).get("E_waist_pitch_rad", 10.0))
        )
    best = max(candidates, key=lambda item: item["score"], default=None)
    if best is not None:
        observed["best"] = best
    # One bounded rescue is allowed if the constrained output rows alone did
    # not produce a usable canary. It unfreezes only the last hidden layer,
    # keeps a stronger exact teacher, and never broadens the action rows.
    if not any(item["beta06"]["gate"]["pass"] for item in candidates) and previous is not None and time.time() < campaign.stop_training:
        rescue = worker(
            campaign, "phase4_sagittal_rescue_last_hidden", mode="train", iterations=20,
            stage_mode="SAGITTAL", actor_update_mode="lower", anchor_total=0.50,
            lower_lr=2.0e-6, upper_lr=1.0e-5, curriculum_start=75,
            resume=previous, unfreeze_last_hidden=True, teacher_strong=0.50,
            teacher_allowed=0.01, save_iterations="95",
        )
        observed["rescue"] = rescue
        rescue_ckpt = final_checkpoint(rescue)
        if rescue.get("status") == "PASS" and rescue_ckpt is not None:
            rescue_export = export_checkpoint(campaign, "phase4_rescue", rescue_ckpt)
            observed["rescue_export"] = rescue_export
            if rescue_export.get("status") == "PASS":
                rescue_policy = Path(rescue_export["onnx"])
                rescue_beta = evaluate(campaign, "phase4_rescue_beta06", rescue_policy, beta=6, seed=9696, views="overview,side", no_video=False)
                rescue_q0 = evaluate(campaign, "phase4_rescue_q0", rescue_policy, beta=0, seed=9697, no_video=True)
                rescue_entry = {"iteration": 95, "checkpoint": str(rescue_ckpt), "export": rescue_export, "beta06": {"report": rescue_beta, "gate": locomotion_gate(rescue_beta, rescue_q0)}, "q0_reference": rescue_q0, "score": 0.0}
                rescue_entry["score"] = (
                    float(rescue_entry["beta06"]["gate"]["ratios"].get("Rx") or -10.0)
                    - 0.5 * float(rescue_entry["beta06"]["gate"]["ratios"].get("Rroot") or 10.0)
                    - 0.5 * float(rescue_entry["beta06"]["gate"]["ratios"].get("Rline") or 10.0)
                    - float(rescue_beta.get("waist_tracking", {}).get("E_waist_pitch_rad", 10.0))
                )
                observed["evaluations"].append(rescue_entry)
                if best is None or rescue_entry["score"] > best["score"]:
                    best = rescue_entry
                    observed["best"] = best
    if best is not None:
        observed["best_checkpoint"] = best.get("checkpoint")
        observed["best_onnx"] = best.get("export", {}).get("onnx")
    passed = bool(best and best.get("beta06", {}).get("gate", {}).get("pass"))
    status = "PASS" if passed else "FAIL_SAGITTAL_ADAPTATION"
    campaign.state["artifacts"]["phase4_best_checkpoint"] = observed.get("best_checkpoint")
    campaign.state["artifacts"]["phase4_best_onnx"] = observed.get("best_onnx")
    campaign._write_state()
    campaign.phase_analysis(
        4,
        {"fresh_critics": True, "upper_frozen": True, "adaptation_ratio": 0.60, "anchor_ratio": 0.40, "allowed_lower_rows": "hip_pitch/knee/ankle_pitch/waist_pitch", "max_actor_iterations": 75},
        observed,
        "Sagittal adaptation is evaluated against matched q0 references at each checkpoint; the exact actor teacher remains on nonallowed rows and one bounded last-hidden rescue is used only if needed.",
        "VALID_PHASE4_TRAINING" if passed else "VALID_PHASE4_FAILURE",
        "PHASE5_MULTI_SEED_BETA_SELECTION" if passed else "FINAL_FAILURE_REPORT",
        status,
    )
    return observed


def phase5(campaign: ResumeCampaign, phase4_observed: dict, force: bool = False) -> dict:
    if phase_already_done(campaign, 5) and not force:
        return campaign.state["phases"]["5"].get("OBSERVED", {})
    if not phase4_observed.get("best_onnx"):
        observed = {"status": "SKIPPED_NO_PHASE4_POLICY", "reason": "No usable sagittal checkpoint"}
        campaign.phase_analysis(5, {"multi_seed_beta_selection": True}, observed, "Phase 4 did not produce an exportable policy.", "NOT_RUN_DUE_TO_PRECONDITION", "FINAL_FAILURE_REPORT", "SKIPPED")
        return observed
    campaign.set_campaign_status("PHASE5_RUNNING", "PHASE5_MULTI_SEED_BETA_SELECTION")
    campaign.event("PHASE5", "START", "RUNNING", "three-seed beta selection")
    policy = Path(phase4_observed["best_onnx"])
    q0 = evaluate(campaign, "phase5_matched_q0", policy, beta=0, seed=9800, no_video=True)
    static = load_static_candidates()
    all_rows = []
    for beta in BETAS:
        posture_id = POSTURE_FOR_BETA[beta]
        seeds = []
        for index, seed in enumerate((9810 + beta, 9910 + beta, 10010 + beta)):
            report = evaluate(campaign, f"phase5_beta{beta:02d}_seed{index + 1}", policy, beta=beta, posture_id="Q0", seed=seed, views="overview,side" if index == 0 else "", no_video=index != 0)
            gate = locomotion_gate(report, q0)
            row = {"beta_deg": beta, "seed": seed, "report": report, "gate": gate, "static_geometry": static_geometry(posture_id, static)}
            seeds.append(row)
            all_rows.append(row)
    aggregate = {}
    for beta in BETAS:
        rows = [row for row in all_rows if row["beta_deg"] == beta]
        aggregate[str(beta)] = {
            "seed_rows": rows,
            "all_three_locomotion_pass": bool(rows) and all(row["gate"]["pass"] for row in rows),
            "median_E_waist": float(np.median([row["report"].get("waist_tracking", {}).get("E_waist_pitch_rad", 99.0) for row in rows])) if rows else None,
        }
    passing = [int(beta) for beta in BETAS if aggregate[str(beta)]["all_three_locomotion_pass"]]
    selected = max(passing) if passing else None
    observed = {"policy": str(policy), "matched_q0": q0, "by_beta": aggregate, "passing_betas": passing, "selected_beta": selected}
    if selected is not None:
        selected_id = POSTURE_FOR_BETA[selected]
        observed["selected_posture_id"] = selected_id
        campaign.state["selected_beta"] = selected
        campaign.state["selected_posture_id"] = selected_id
    campaign.state["artifacts"]["phase5_policy"] = str(policy)
    campaign._write_state()
    campaign.phase_analysis(5, {"beta_degrees": [4, 6, 8], "seeds_per_beta": 3, "locomotion_gate": "Rx>=.90,Rroot<=1.25,Rline<=1.25,no fall/contact"}, observed, "The largest beta is selected only after all three deterministic seeds pass the locomotion gate; static elbow/rho/clearance fields remain provenance and tie-break diagnostics.", "VALID_MULTI_SEED_SELECTION" if selected is not None else "VALID_NO_BETA_PASS", "PHASE6_ROBUSTNESS_RETENTION" if selected is not None else "FINAL_FAILURE_REPORT", "PASS" if selected is not None else "FAIL")
    return observed


def retention_row(report: dict) -> dict:
    displacement = report.get("displacement", {})
    root = report.get("root_tracking", {})
    line = report.get("pushing_geometry", {})
    return {
        "delta_x_m": float(displacement.get("delta_x_m", 0.0)),
        "E_root": float(root.get("E_root", 0.0)),
        "e_push_line_m": float(line.get("e_push_line_m", 0.0)),
        "fall": bool(report.get("fall", True)),
        "contact": bool(report.get("unexpected_nonfoot_contact_over5N", {}).get("present", False)),
    }


def retention_gate(reports: list[dict]) -> dict:
    rows = [retention_row(report) for report in reports]
    if not rows:
        return {"pass": False, "gate": {"no_samples": False}, "rows": []}
    gate = {
        "Retain_forward_ge_0.95": min(row["delta_x_m"] for row in rows) / ORIGINAL_Q0["delta_x_m"] >= 0.95,
        "Retain_root_le_1.15": max(row["E_root"] for row in rows) / ORIGINAL_Q0["E_root"] <= 1.15,
        "Retain_line_le_1.25": max(row["e_push_line_m"] for row in rows) / ORIGINAL_Q0["e_push_line_m"] <= 1.25,
        "no_fall": all(not row["fall"] for row in rows),
        "no_nonfoot_contact": all(not row["contact"] for row in rows),
    }
    return {
        "pass": all(gate.values()),
        "gate": gate,
        "rows": rows,
        "Retain_forward": min(row["delta_x_m"] for row in rows) / ORIGINAL_Q0["delta_x_m"],
        "Retain_root": max(row["E_root"] for row in rows) / ORIGINAL_Q0["E_root"],
        "Retain_line": max(row["e_push_line_m"] for row in rows) / ORIGINAL_Q0["e_push_line_m"],
    }


def phase6(campaign: ResumeCampaign, phase4_observed: dict, phase5_observed: dict, force: bool = False) -> dict:
    if phase_already_done(campaign, 6) and not force:
        return campaign.state["phases"]["6"].get("OBSERVED", {})
    selected = phase5_observed.get("selected_beta")
    policy_path = phase4_observed.get("best_onnx")
    checkpoint_path = phase4_observed.get("best_checkpoint")
    if selected is None or not policy_path or not checkpoint_path:
        observed = {"status": "SKIPPED_NO_ROBUST_A1_SELECTION", "reason": "Phase 5 has no selected beta"}
        campaign.phase_analysis(6, {"selected_beta": True, "five_seed_candidate_and_q0_retention": True}, observed, "Robustness cannot be evaluated without a selected Phase-5 beta and checkpoint.", "NOT_RUN_DUE_TO_PRECONDITION", "FINAL_FAILURE_REPORT", "SKIPPED")
        return observed
    campaign.set_campaign_status("PHASE6_RUNNING", "PHASE6_ROBUSTNESS_RETENTION")
    campaign.event("PHASE6", "START", "RUNNING", "five-seed selected beta and q0 retention")
    policy = Path(policy_path)
    candidate_reports, q0_reports = [], []
    for index, seed in enumerate((10101, 10102, 10103, 10104, 10105)):
        q0_report = evaluate(campaign, f"phase6_q0_seed{index + 1}", policy, beta=0, seed=seed, no_video=True)
        candidate_report = evaluate(campaign, f"phase6_beta{int(selected):02d}_seed{index + 1}", policy, beta=int(selected), seed=seed, posture_id="Q0", no_video=True)
        q0_reports.append(q0_report)
        candidate_reports.append(candidate_report)
    candidate_gates = [locomotion_gate(candidate, q0) for candidate, q0 in zip(candidate_reports, q0_reports)]
    candidate_pass = all(item["pass"] for item in candidate_gates)
    retention = retention_gate(q0_reports)
    observed = {
        "selected_beta": selected,
        "policy": str(policy),
        "candidate_reports": candidate_reports,
        "candidate_gates": candidate_gates,
        "q0_reports": q0_reports,
        "q0_retention": retention,
        "robust_pass_before_rescue": bool(candidate_pass and retention["pass"]),
    }
    if not (candidate_pass and retention["pass"]) and time.time() < campaign.stop_training:
        rescue = worker(
            campaign, "phase6_anchor50_rescue", mode="train", iterations=20,
            stage_mode="SAGITTAL", actor_update_mode="lower", anchor_total=0.50,
            lower_lr=2.0e-6, upper_lr=1.0e-5, curriculum_start=75,
            resume=Path(checkpoint_path), teacher_strong=0.50, teacher_allowed=0.01,
            save_iterations="95",
        )
        observed["rescue_worker"] = rescue
        rescue_ckpt = final_checkpoint(rescue)
        if rescue.get("status") == "PASS" and rescue_ckpt is not None:
            rescue_export = export_checkpoint(campaign, "phase6_anchor50_rescue", rescue_ckpt)
            observed["rescue_export"] = rescue_export
            if rescue_export.get("status") == "PASS":
                rescue_policy = Path(rescue_export["onnx"])
                rescue_q0, rescue_candidate = [], []
                for index, seed in enumerate((10201, 10202, 10203)):
                    q0_run = evaluate(campaign, f"phase6_rescue_q0_seed{index + 1}", rescue_policy, beta=0, seed=seed, no_video=True)
                    candidate_run = evaluate(campaign, f"phase6_rescue_beta{int(selected):02d}_seed{index + 1}", rescue_policy, beta=int(selected), seed=seed, posture_id="Q0", no_video=True)
                    rescue_q0.append(q0_run); rescue_candidate.append(candidate_run)
                rescue_gates = [locomotion_gate(candidate, q0) for candidate, q0 in zip(rescue_candidate, rescue_q0)]
                rescue_retention = retention_gate(rescue_q0)
                observed["rescue_evaluations"] = {"candidate": rescue_candidate, "candidate_gates": rescue_gates, "q0": rescue_q0, "retention": rescue_retention}
                if all(item["pass"] for item in rescue_gates) and rescue_retention["pass"]:
                    observed["selected_policy_after_rescue"] = rescue_export["onnx"]
                    observed["selected_checkpoint_after_rescue"] = str(rescue_ckpt)
                    observed["robust_pass_after_rescue"] = True
                    policy = rescue_policy
                    checkpoint_path = str(rescue_ckpt)
                    candidate_pass = True
                    retention = rescue_retention
    robust_pass = bool(observed.get("robust_pass_after_rescue", candidate_pass and retention["pass"]))
    observed["robust_pass"] = robust_pass
    if robust_pass:
        campaign.state["artifacts"]["phase6_best_checkpoint"] = str(checkpoint_path)
        campaign.state["artifacts"]["phase6_best_onnx"] = str(policy)
    campaign.state["artifacts"]["phase6_retention"] = observed
    campaign._write_state()
    campaign.phase_analysis(
        6,
        {"selected_beta": selected, "candidate_seeds": 5, "q0_seeds": 5, "retention_gate": "forward>=.95,root<=1.15,line<=1.25,no fall/contact"},
        observed,
        "Robustness requires every selected-beta seed and every q0 retention seed to pass; one anchor50/teacher-strong rescue is allowed and is recorded separately.",
        "VALID_ROBUST_A1" if robust_pass else "VALID_A1_ROBUSTNESS_FAILURE",
        "PHASE7_A2_UPPER_POSTURE_ADAPTATION" if robust_pass else "FINAL_FAILURE_REPORT",
        "PASS" if robust_pass else "FAIL_FORGETTING_OR_ROBUSTNESS",
    )
    return observed


def a2_gate(report: dict, q0_report: dict) -> dict:
    motion = locomotion_gate(report, q0_report)
    upper = report.get("upper_tracking", {})
    q0_upper = q0_report.get("upper_tracking", {})
    candidate_mae = float(upper.get("E_q_MAE_rad", 99.0))
    reference_mae = float(q0_upper.get("E_q_MAE_rad", 0.0))
    ratios = motion["ratios"]
    palm = report.get("physical_palm", {}).get("walk", {})
    physical = bool(report.get("physical_palm", {}).get("semantic_valid_existing_10deg_and_front", False))
    ddrop = float(report.get("physical_palm", {}).get("Ddrop_m", 99.0) or 99.0)
    gate = dict(motion["gate"])
    gate.update({
        "Rupper_le_2.0": reference_mae > 1.0e-9 and candidate_mae / reference_mae <= 2.0,
        "Ddrop_le_0.03": ddrop <= 0.03,
        "physical_palm_semantics": physical,
        "palm_summary_present": bool(palm),
    })
    return {"gate": gate, "pass": all(gate.values()), "ratios": {**ratios, "Rupper": candidate_mae / reference_mae if reference_mae > 1.0e-9 else None}, "Ddrop_m": ddrop}


def phase7(campaign: ResumeCampaign, phase5_observed: dict, phase6_observed: dict, force: bool = False) -> dict:
    if phase_already_done(campaign, 7) and not force:
        return campaign.state["phases"]["7"].get("OBSERVED", {})
    if not phase6_observed.get("robust_pass"):
        observed = {"status": "SKIPPED_NO_ROBUST_A1", "reason": "Phase 6 robustness/retention gate did not pass"}
        campaign.phase_analysis(7, {"a2_alpha_curriculum": True}, observed, "The campaign contract permits A2 only after robust A1 and q0 retention pass.", "NOT_RUN_DUE_TO_PRECONDITION", "FINAL_FAILURE_REPORT", "SKIPPED")
        return observed
    if campaign.stop_training - time.time() < 90.0 * 60.0:
        observed = {"status": "SKIPPED_TIME_RESERVE", "remaining_training_s": campaign.stop_training - time.time()}
        campaign.phase_analysis(7, {"a2_alpha_curriculum": True, "minimum_remaining_s": 5400}, observed, "The final 45-minute deterministic evaluation reserve must be preserved.", "NOT_RUN_TIME_RESERVE", "FINAL_FAILURE_REPORT", "SKIPPED")
        return observed
    campaign.set_campaign_status("PHASE7_RUNNING", "PHASE7_A2_UPPER_POSTURE_ADAPTATION")
    campaign.event("PHASE7", "START", "RUNNING", "alpha curriculum upper posture adaptation")
    selected = int(phase5_observed["selected_beta"])
    posture_id = POSTURE_FOR_BETA[selected]
    previous_value = (
        phase6_observed.get("selected_checkpoint_after_rescue")
        or phase6_observed.get("policy_checkpoint")
        or campaign.state["artifacts"].get("phase6_best_checkpoint")
        or campaign.state["artifacts"].get("phase4_best_checkpoint")
    )
    if not previous_value:
        observed = {"status": "BLOCKED_A2_CHECKPOINT_MISSING"}
        campaign.phase_analysis(7, {"a2_alpha_curriculum": True}, observed, "No robust A1 checkpoint is available for A2.", "BLOCKED_TRAINING_STACK", "FINAL_FAILURE_REPORT", "FAIL")
        return observed
    previous = Path(previous_value)
    if not previous.is_file():
        observed = {"status": "BLOCKED_A2_CHECKPOINT_MISSING", "checkpoint": str(previous)}
        campaign.phase_analysis(7, {"a2_alpha_curriculum": True}, observed, "No robust A1 checkpoint is available for A2.", "BLOCKED_TRAINING_STACK", "FINAL_FAILURE_REPORT", "FAIL")
        return observed
    observed = {"selected_beta": selected, "posture_id": posture_id, "chunks": [], "evaluations": []}
    chunks = ((0, 25), (25, 50), (50, 100))
    for start, target in chunks:
        result = worker(
            campaign, f"phase7_a2_iter{target:04d}", mode="train", iterations=target - start,
            stage_mode="A2", actor_update_mode="both", anchor_total=0.40,
            lower_lr=2.0e-6, upper_lr=2.0e-6, curriculum_start=start,
            resume=previous, logical_start=0 if start == 0 else None,
            teacher_strong=0.25, teacher_allowed=0.02, a2_posture_id=posture_id,
            save_iterations="25,50,100",
        )
        observed["chunks"].append({"target_iteration": target, "worker": result})
        if result.get("status") != "PASS":
            break
        previous = final_checkpoint(result)
        if previous is None:
            break
        exported = export_checkpoint(campaign, f"phase7_a2_iter{target:04d}", previous)
        item = {"iteration": target, "checkpoint": str(previous), "export": exported}
        if exported.get("status") == "PASS":
            policy = Path(exported["onnx"])
            report = evaluate(campaign, f"phase7_a2_iter{target:04d}_alpha1", policy, beta=selected, posture_id=posture_id, seed=10300 + target, views="overview,side" if target in (50, 100) else "", no_video=target not in (50, 100))
            q0 = evaluate(campaign, f"phase7_a2_iter{target:04d}_q0", policy, beta=0, seed=10400 + target, no_video=True)
            q0_retention = retention_gate([q0])
            candidate_gate = a2_gate(report, q0)
            candidate_gate["q0_retention"] = q0_retention["pass"]
            candidate_gate["pass"] = bool(candidate_gate["pass"] and q0_retention["pass"])
            item["alpha1"] = {"report": report, "gate": candidate_gate}
            item["q0_retention"] = q0_retention
            item["q0"] = q0
            observed["evaluations"].append(item)
        else:
            observed["evaluations"].append(item)
    passing = [item for item in observed["evaluations"] if item.get("alpha1", {}).get("gate", {}).get("pass")]
    best = passing[-1] if passing else max(observed["evaluations"], key=lambda item: item.get("alpha1", {}).get("gate", {}).get("ratios", {}).get("Rx") or -99.0, default=None)
    observed["best"] = best
    observed["alpha1_pass"] = bool(passing)
    if best:
        observed["best_checkpoint"] = best.get("checkpoint")
        observed["best_onnx"] = best.get("export", {}).get("onnx")
    campaign.state["artifacts"]["phase7_best_checkpoint"] = observed.get("best_checkpoint")
    campaign.state["artifacts"]["phase7_best_onnx"] = observed.get("best_onnx")
    campaign._write_state()
    status = "PASS" if observed["alpha1_pass"] else "FAIL_UPPER_WORKSPACE_ADAPTATION"
    campaign.phase_analysis(7, {"alpha_schedule": {"0-25": [0.25, 0.50], "25-50": [0.50, 0.75], "50+": [0.75, 1.0]}, "q0_retention_required": True}, observed, "Only alpha=1 full calibrated posture and q0 retention may promote Stage A; intermediate alpha metrics are diagnostic.", "VALID_A2_PASS" if observed["alpha1_pass"] else "VALID_A2_FAILURE", "FINAL_DETERMINISTIC_EVALUATION" if observed["alpha1_pass"] else "FINAL_FAILURE_REPORT", status)
    return observed


def make_comparison_grid(campaign: ResumeCampaign, items: list[dict]) -> dict:
    """Tile complete evaluator videos with candidate labels and key metrics."""
    import cv2

    valid = [item for item in items if item.get("path") and Path(item["path"]).is_file()]
    output = campaign.run_root / "videos" / "comparison_grid.mp4"
    if not valid:
        return {"status": "FAIL", "error": "NO_VIDEO_ITEMS", "path": str(output)}
    tile_w, tile_h, fps = 640, 480, 40.0
    captures = [(item, cv2.VideoCapture(str(Path(item["path"])))) for item in valid]
    counts = [int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for _, cap in captures]
    frame_count = min(count for count in counts if count > 0)
    columns = 2
    rows = int(math.ceil(len(captures) / columns))
    writer = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (columns * tile_w, rows * tile_h))
    if not writer.isOpened():
        for _, cap in captures:
            cap.release()
        return {"status": "FAIL", "error": "GRID_VIDEO_WRITER_OPEN_FAILED", "path": str(output)}
    decoded = 0
    try:
        for _ in range(frame_count):
            canvas = np.zeros((rows * tile_h, columns * tile_w, 3), dtype=np.uint8)
            ok_any = False
            for index, (item, cap) in enumerate(captures):
                ok, frame = cap.read()
                if not ok:
                    continue
                ok_any = True
                frame = cv2.resize(frame, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
                x, y = (index % columns) * tile_w, (index // columns) * tile_h
                canvas[y:y + tile_h, x:x + tile_w] = frame
                lines = [str(item.get("label", "candidate")), str(item.get("metrics", ""))]
                overlay = canvas[y:y + 48, x:x + tile_w].copy()
                cv2.rectangle(overlay, (0, 0), (tile_w, 48), (0, 0, 0), -1)
                canvas[y:y + 48, x:x + tile_w] = cv2.addWeighted(overlay, 0.65, canvas[y:y + 48, x:x + tile_w], 0.35, 0.0)
                for line_index, line in enumerate(lines):
                    cv2.putText(canvas, line[:92], (8, 19 + line_index * 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (245, 245, 245), 1, cv2.LINE_AA)
            if not ok_any:
                break
            writer.write(canvas)
            decoded += 1
    finally:
        writer.release()
        for _, cap in captures:
            cap.release()
    return {
        "status": "PASS" if decoded >= 2 else "FAIL",
        "path": str(output),
        "frame_count": decoded,
        "fps": fps,
        "duration_s": decoded / fps if fps else 0.0,
        "items": valid,
    }


def final_evaluation(campaign: ResumeCampaign, phase4_observed: dict, phase5_observed: dict, phase6_observed: dict, phase7_observed: dict) -> dict:
    campaign.set_campaign_status("FINAL_EVALUATION_RUNNING", "FINAL_DETERMINISTIC_EVALUATION")
    campaign.event("FINAL", "START", "RUNNING", "deterministic videos and artifact report")
    selected_beta = int(phase5_observed.get("selected_beta") or 6)
    selected_posture = phase5_observed.get("selected_posture_id") or POSTURE_FOR_BETA[selected_beta]
    a2_policy = phase7_observed.get("best_onnx")
    a1_policy = phase6_observed.get("selected_policy_after_rescue") or phase6_observed.get("policy") or phase4_observed.get("best_onnx")
    if not a1_policy:
        a1_policy = campaign.state.get("artifacts", {}).get("phase4_best_onnx")
    supervised_policy = campaign.state.get("artifacts", {}).get("phase2_onnx")
    final_policy = a2_policy or a1_policy or supervised_policy
    if not final_policy:
        final_policy = str(SOURCE_ARTIFACTS / "bootstrap_actor.onnx")

    evaluations = {}
    video_items = []
    # The final set is deliberately small, but each requested video is a full
    # 11-second evaluator rollout under the same frozen no-box contract.
    if supervised_policy:
        report = evaluate(campaign, "final_supervised_waist06", Path(supervised_policy), beta=6, seed=11006, views="overview,side", no_video=False)
        evaluations["supervised_waist6"] = report
        video_items.append({"label": "SUPERVISED WAIST 6deg", "path": report.get("videos", {}).get("overview", {}).get("path"), "metrics": "Ew={:.3f}".format(report.get("waist_tracking", {}).get("E_waist_pitch_rad", 99.0))})
    if a1_policy:
        report = evaluate(campaign, "final_a1_best", Path(a1_policy), beta=selected_beta, posture_id="Q0", seed=11010, views="overview,side", no_video=False)
        evaluations["a1_best"] = report
        video_items.append({"label": f"A1 BEST beta={selected_beta}", "path": report.get("videos", {}).get("overview", {}).get("path"), "metrics": "dx={:.2f} Eroot={:.3f}".format(report.get("displacement", {}).get("delta_x_m", 0.0), report.get("root_tracking", {}).get("E_root", 0.0))})
    if final_policy:
        q0_report = evaluate(campaign, "final_q0_reference", Path(final_policy), beta=0, posture_id="Q0", seed=11020, views="overview,side", no_video=False)
        retention_report = evaluate(campaign, "final_q0_retention", Path(final_policy), beta=0, posture_id="Q0", seed=11021, views="overview", no_video=False)
        evaluations["q0_reference"] = q0_report
        evaluations["q0_retention"] = retention_report
        evaluations["q0_retention_gate"] = retention_gate([retention_report])
        video_items.append({"label": "Q0 RETENTION", "path": retention_report.get("videos", {}).get("overview", {}).get("path"), "metrics": "dx={:.2f} line={:.3f}".format(retention_report.get("displacement", {}).get("delta_x_m", 0.0), retention_report.get("pushing_geometry", {}).get("e_push_line_m", 0.0))})
    if a2_policy:
        report = evaluate(campaign, "final_a2_alpha1", Path(a2_policy), beta=selected_beta, posture_id=selected_posture, seed=11030, views="overview,side,front", no_video=False)
        evaluations["a2_alpha1"] = report
        video_items.append({"label": f"A2 alpha1 {selected_posture}", "path": report.get("videos", {}).get("overview", {}).get("path"), "metrics": "dx={:.2f} palm={}".format(report.get("displacement", {}).get("delta_x_m", 0.0), report.get("physical_palm", {}).get("semantic_valid_existing_10deg_and_front", False))})
    if not a2_policy and not phase4_observed.get("best_onnx"):
        report = evaluate(campaign, "final_failure_canary", Path(supervised_policy or SOURCE_ARTIFACTS / "bootstrap_actor.onnx"), beta=6, posture_id="Q0", seed=11040, views="overview,side", no_video=False)
        evaluations["failure_canary"] = report
        video_items.append({"label": "FAILURE CANARY", "path": report.get("videos", {}).get("overview", {}).get("path"), "metrics": "no promoted A1 policy"})
    grid = make_comparison_grid(campaign, video_items)
    stage_status = "FAIL_NO_WAIST_ADAPTATION"
    final_q0_retention_pass = bool(evaluations.get("q0_retention_gate", {}).get("pass", False))
    if phase4_observed.get("status") == "BLOCKED_TRAINING_STACK":
        stage_status = "BLOCKED_TRAINING_STACK"
    elif phase7_observed.get("alpha1_pass") and phase6_observed.get("robust_pass") and final_q0_retention_pass:
        stage_status = "PASS"
    elif phase6_observed.get("robust_pass"):
        stage_status = "FAIL_UPPER_WORKSPACE_ADAPTATION"
    elif phase4_observed.get("best_onnx"):
        stage_status = "FAIL_FORGETTING_OR_ROBUSTNESS"
    final = {
        "run_root": str(campaign.run_root),
        "stage_a_status": stage_status,
        "promotable_checkpoint": phase7_observed.get("best_checkpoint") if stage_status == "PASS" else None,
        "promotable_onnx": phase7_observed.get("best_onnx") if stage_status == "PASS" else None,
        "selected_beta": selected_beta if phase5_observed.get("selected_beta") is not None else None,
        "selected_posture_id": selected_posture if phase5_observed.get("selected_beta") is not None else None,
        "evaluations": evaluations,
        "final_q0_retention_pass": final_q0_retention_pass,
        "comparison_grid": grid,
        "video_items": video_items,
        "official_provenance": campaign.state.get("official_provenance"),
        "training_stop_unix_s": campaign.stop_training,
        "hard_deadline_unix_s": campaign.hard_deadline,
        "no_box_no_contact_no_force": True,
        "next": "STOP_NO_STAGE_B_BOX_ATTACH_PUSH",
    }
    write_json(campaign.run_root / "final_report.json", final)
    campaign.state["final"] = final
    campaign.state["status"] = "COMPLETE"
    campaign.state["next_branch"] = "STOP_NO_STAGE_B_BOX_ATTACH_PUSH"
    campaign._write_state()
    campaign.event("FINAL", "COMPLETE", "PASS" if stage_status == "PASS" else "FAIL", stage_status)
    return final


def recover_phase3_if_needed(campaign: ResumeCampaign) -> None:
    """Complete the no-PPO canary phase when the legacy driver stopped early."""
    campaign.refresh()
    if "3" in campaign.state.get("phases", {}):
        return
    phase2_policy = Path(campaign.state["artifacts"]["phase2_onnx"])
    campaign.set_campaign_status("PHASE3_RECOVERY_RUNNING", "PHASE4_CONSTRAINED_SAGITTAL_PPO")
    campaign.event("PHASE3", "RECOVERY_START", "RUNNING", "legacy driver stopped on fall-before-walk; complete remaining canaries")
    reports = {}
    old_q0 = load_json(campaign.run_root / "eval" / "phase3_q0_reference" / "phase3_q0_reference.json", {})
    reports["q0_legacy"] = old_q0
    q0 = evaluate(campaign, "phase3_recovery_q0", phase2_policy, beta=0, seed=8099, views="overview", no_video=False)
    reports["q0"] = q0
    for beta in BETAS:
        label = f"phase3_recovery_beta{beta:02d}"
        reports[str(beta)] = evaluate(
            campaign, label, phase2_policy, beta=beta, posture_id="Q0", seed=8100 + beta,
            views="overview,side,front" if beta == 6 else "overview,side", no_video=False,
        )
    baseline = reports["q0"]
    rows = {}
    for key, report in reports.items():
        if key == "q0_legacy":
            continue
        rows[key] = {
            "report": report,
            "gate": locomotion_gate(report, baseline) if key != "q0" else None,
            "waist_tracking": report.get("waist_tracking", {}),
            "videos": report.get("videos", {}),
        }
    observed = {
        "legacy_q0_report": old_q0,
        "canaries": rows,
        "candidate_passes": [key for key, row in rows.items() if (row.get("gate") or {}).get("pass")],
    }
    campaign.state["phase3_metrics"] = rows
    campaign._write_state()
    campaign.phase_analysis(
        3,
        {"beta_deg": [4, 6, 8], "no_box": True, "no_PPO": True, "partial_failure_reports_allowed": True},
        observed,
        "The supervised bootstrap fell before WALK in the legacy q0 canary. The failure is retained and the remaining beta canaries are completed with explicit invalid-WALK diagnostics; no canary pass is inferred from stand-only metrics.",
        "VALID_DYNAMIC_CANARY_FAILURE_OR_PARTIAL",
        "PHASE4_CONSTRAINED_SAGITTAL_PPO",
        "FAIL",
    )



def wait_for_phase3(campaign: ResumeCampaign) -> None:
    while True:
        campaign.refresh()
        status = campaign.state.get("status")
        if "3" in campaign.state.get("phases", {}):
            return
        q0_report = campaign.run_root / "eval" / "phase3_q0_reference" / "phase3_q0_reference.json"
        if q0_report.is_file():
            recover_phase3_if_needed(campaign)
            return
        if status in {"BLOCKED_OR_FAILED", "BLOCKED_TRAINING_STACK", "COMPLETE"}:
            raise RuntimeError(f"UPSTREAM_DRIVER_STOPPED:{status}")
        if time.time() >= campaign.hard_deadline:
            raise RuntimeError("CAMPAIGN_WATCHDOG_EXPIRED_WHILE_WAITING_FOR_PHASE3")
        time.sleep(10.0)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--wait-for-phase3", action="store_true")
    args = parser.parse_args()
    campaign = ResumeCampaign(args.run_root)
    try:
        if args.wait_for_phase3:
            wait_for_phase3(campaign)
        campaign.refresh()
        phase4_observed = phase4(campaign)
        if phase4_observed.get("status") == "BLOCKED_TRAINING_STACK":
            final_evaluation(campaign, phase4_observed, {}, {}, {})
            return 1
        phase5_observed = phase5(campaign, phase4_observed)
        phase6_observed = phase6(campaign, phase4_observed, phase5_observed)
        phase7_observed = phase7(campaign, phase5_observed, phase6_observed)
        final_evaluation(campaign, phase4_observed, phase5_observed, phase6_observed, phase7_observed)
        return 0
    except Exception as exc:
        payload = {"status": "BLOCKED_OR_FAILED", "error": f"{type(exc).__name__}: {exc}"}
        write_json(campaign.run_root / "continuation_error.json", payload)
        campaign.state.update(payload)
        campaign.state["next_branch"] = "STOP_CAMPAIGN"
        campaign._write_state()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
