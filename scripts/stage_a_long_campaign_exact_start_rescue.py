#!/usr/bin/env python3
"""Exact-recovered-actor rescue branch for the long Stage-A campaign.

The first constrained branch intentionally records the behavior of the
supervised waist bootstrap.  This branch answers the separate question from
the trusted starting point: can the lower sagittal rows adapt while the
official actor remains the teacher?  It never creates a box or force task.
"""

from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path

import stage_a_long_campaign_continuation as cont


def save_branch_analysis(campaign, observed, status, next_branch):
    path = campaign.run_root / "phase_4b_exact_start_analysis.json"
    payload = {
        "phase": "4b_exact_start_rescue",
        "status": status,
        "EXPECTED": {
            "bootstrap": "exact recovered official actors",
            "fresh_critics": True,
            "lower_contract": "sagittal rows only",
            "no_box": True,
        },
        "OBSERVED": observed,
        "WHY": "The preceding Phase-4 branch used a supervised actor whose offline waist response did not survive dynamic deployment; this branch isolates the exact recovered actor as the starting point.",
        "VALID_OR_INVALID": "VALID_EXACT_START_RESCUE" if status == "PASS" else "VALID_EXACT_START_FAILURE",
        "NEXT_BRANCH": next_branch,
        "run_root": str(campaign.run_root),
    }
    cont.write_json(path, payload)
    md = campaign.run_root / "phase_4b_exact_start_analysis.md"
    md.write_text("# Exact-start rescue analysis\n\n" + json.dumps(cont.base.safe(payload), indent=2) + "\n")
    campaign.state.setdefault("branches", {})["4b_exact_start"] = payload
    campaign._write_state()
    return payload


def backup_previous_phase_outputs(campaign):
    for number in (5, 6, 7):
        for suffix in ("json", "md"):
            source = campaign.run_root / f"phase_{number}_analysis.{suffix}"
            target = campaign.run_root / f"phase_{number}_analysis_initial_branch.{suffix}"
            if source.is_file() and not target.exists():
                shutil.copy2(source, target)
    final = campaign.run_root / "final_report.json"
    if final.is_file() and not (campaign.run_root / "final_report_initial_branch.json").exists():
        shutil.copy2(final, campaign.run_root / "final_report_initial_branch.json")


def run_exact_branch(campaign):
    campaign.set_campaign_status("PHASE4B_RUNNING", "PHASE4B_EXACT_RECOVERED_ACTOR_RESCUE")
    campaign.event("PHASE4B", "START", "RUNNING", "exact actor bootstrap, fresh critics")
    observed = {"warmup": None, "chunks": [], "evaluations": []}
    warmup = cont.worker(
        campaign,
        "phase4b_exact_critic_warmup",
        mode="warmup",
        iterations=5,
        stage_mode="SAGITTAL",
        actor_update_mode="none",
        anchor_total=0.40,
        lower_lr=5.0e-6,
        upper_lr=1.0e-5,
        curriculum_start=0,
        bootstrap_root=cont.SOURCE_ARTIFACTS,
        logical_start=0,
        teacher_strong=0.25,
        teacher_allowed=0.02,
        save_iterations="5",
    )
    observed["warmup"] = warmup
    if warmup.get("status") != "PASS":
        save_branch_analysis(campaign, observed, "FAIL", "STOP_CAMPAIGN")
        return observed
    previous = cont.final_checkpoint(warmup)
    if previous is None:
        save_branch_analysis(campaign, observed, "FAIL", "STOP_CAMPAIGN")
        return observed

    chunks = ((0, 15), (15, 25), (25, 40), (40, 60), (60, 75))
    for start, target in chunks:
        result = cont.worker(
            campaign,
            f"phase4b_exact_iter{target:04d}",
            mode="train",
            iterations=target - start,
            stage_mode="SAGITTAL",
            actor_update_mode="lower",
            anchor_total=0.40,
            lower_lr=5.0e-6,
            upper_lr=1.0e-5,
            curriculum_start=start,
            resume=previous,
            logical_start=0 if start == 0 else None,
            teacher_strong=0.25,
            teacher_allowed=0.02,
            save_iterations="15,25,40,60,75",
        )
        entry = {"target_iteration": target, "worker": result}
        observed["chunks"].append(entry)
        if result.get("status") != "PASS":
            break
        previous = cont.final_checkpoint(result)
        if previous is None:
            break
        exported = cont.export_checkpoint(campaign, f"phase4b_exact_iter{target:04d}", previous)
        entry["checkpoint"] = str(previous)
        entry["export"] = exported
        if exported.get("status") != "PASS":
            continue
        policy = Path(exported["onnx"])
        beta = cont.evaluate(
            campaign, f"phase4b_exact_iter{target:04d}_beta06", policy,
            beta=6, posture_id="Q0", seed=12000 + target,
            views="overview,side" if target in (15, 40, 75) else "", no_video=target not in (15, 40, 75),
        )
        q0 = cont.evaluate(campaign, f"phase4b_exact_iter{target:04d}_q0", policy, beta=0, posture_id="Q0", seed=12100 + target, no_video=True)
        entry["beta06"] = beta
        entry["q0"] = q0
        entry["gate"] = cont.locomotion_gate(beta, q0)

    valid = [entry for entry in observed["chunks"] if entry.get("export", {}).get("status") == "PASS"]
    for entry in valid:
        ratios = entry.get("gate", {}).get("ratios", {})
        report = entry.get("beta06", {})
        entry["score"] = (
            float(ratios.get("Rx") or -10.0)
            - 0.5 * float(ratios.get("Rroot") or 10.0)
            - 0.5 * float(ratios.get("Rline") or 10.0)
            - float(report.get("waist_tracking", {}).get("E_waist_pitch_rad", 10.0))
        )
    best = max(valid, key=lambda item: item.get("score", -99.0), default=None)
    observed["best"] = best
    observed["best_checkpoint"] = best.get("checkpoint") if best else None
    observed["best_onnx"] = best.get("export", {}).get("onnx") if best else None
    observed["pass"] = bool(best and best.get("gate", {}).get("pass"))
    campaign.state["artifacts"]["phase4_exact_best_checkpoint"] = observed["best_checkpoint"]
    campaign.state["artifacts"]["phase4_exact_best_onnx"] = observed["best_onnx"]
    campaign._write_state()
    save_branch_analysis(campaign, observed, "PASS" if observed["pass"] else "FAIL", "PHASE5_MULTI_SEED_BETA_SELECTION" if observed["best_onnx"] else "FINAL_FAILURE_REPORT")
    return observed


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    parser.add_argument("--wait-for-prior", action="store_true")
    args = parser.parse_args()
    campaign = cont.ResumeCampaign(args.run_root)
    try:
        if args.wait_for_prior:
            while True:
                campaign.refresh()
                active = []
                for line in __import__("subprocess").check_output(["ps", "-eo", "pid=,cmd="], text=True).splitlines():
                    is_python_child = "python" in line and "tmux new-session" not in line and "bash -c" not in line
                    if is_python_child and str(campaign.run_root) in line and ("stage_a_isaaclab_train_worker.py" in line or "stage_a_no_box_evaluator.py" in line or "stage_a_long_campaign_continuation.py" in line):
                        active.append(line)
                if not active:
                    break
                if time.time() >= campaign.hard_deadline:
                    raise RuntimeError("CAMPAIGN_WATCHDOG_EXPIRED_WAITING_PRIOR")
                time.sleep(10.0)
        backup_previous_phase_outputs(campaign)
        exact = run_exact_branch(campaign)
        if not exact.get("best_onnx"):
            final = cont.final_evaluation(campaign, exact, {}, {}, {})
            return 1
        phase5 = cont.phase5(campaign, exact, force=True)
        phase6 = cont.phase6(campaign, exact, phase5, force=True)
        phase7 = cont.phase7(campaign, phase5, phase6, force=True)
        cont.final_evaluation(campaign, exact, phase5, phase6, phase7)
        return 0
    except Exception as exc:
        payload = {"status": "BLOCKED_OR_FAILED", "error": f"{type(exc).__name__}: {exc}"}
        cont.write_json(campaign.run_root / "exact_rescue_error.json", payload)
        campaign.state.update(payload)
        campaign.state["next_branch"] = "STOP_CAMPAIGN"
        campaign._write_state()
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
