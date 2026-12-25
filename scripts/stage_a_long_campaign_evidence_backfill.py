#!/usr/bin/env python3
"""Backfill required no-box videos and finalize the long-campaign evidence.

This script does not train or alter a policy. It replays already evaluated
checkpoint/seed pairs with the existing evaluator so the requested phase
videos are available, then rebuilds the comparison grid from complete videos
and audits the final q0 retention gate.
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import stage_a_long_campaign_continuation as cont


def report_path(root: Path, label: str) -> Path:
    return root / "eval" / label / f"{label}.json"


def video_path(root: Path, label: str, view: str = "overview") -> Path:
    return root / "eval" / label / "videos" / f"{label}_{view}.mp4"


def metric_line(report: dict) -> str:
    displacement = report.get("displacement", {})
    upper = report.get("upper_tracking", {})
    return (
        f"dx={float(displacement.get('delta_x_m', 0.0)):.2f} "
        f"dy={float(displacement.get('delta_y_m', 0.0)):.2f} "
        f"yaw={float(displacement.get('delta_yaw_rad', 0.0)):.2f} "
        f"Eq={float(upper.get('E_q_MAE_rad', 0.0)):.3f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    args = parser.parse_args()
    campaign = cont.ResumeCampaign(args.run_root)
    root = campaign.run_root
    campaign.set_campaign_status("EVIDENCE_BACKFILL_RUNNING", "FINAL_EVIDENCE_BACKFILL")
    campaign.event("FINAL_EVIDENCE", "START", "RUNNING", "no-box video backfill and final gate audit")

    manifest: list[dict] = []

    def replay(label: str, policy: Path, beta: int, posture_id: str, seed: int) -> None:
        expected = video_path(root, label)
        if expected.is_file() and expected.stat().st_size > 100000:
            manifest.append({"label": label, "status": "EXISTING", "video": str(expected)})
            return
        if not policy.is_file():
            manifest.append({"label": label, "status": "SKIPPED_POLICY_MISSING", "policy": str(policy)})
            return
        report = cont.evaluate(
            campaign,
            label,
            policy,
            beta=beta,
            posture_id=posture_id,
            seed=seed,
            views="overview,side",
            no_video=False,
        )
        manifest.append(
            {
                "label": label,
                "status": report.get("status", "FAIL"),
                "policy": str(policy),
                "seed": seed,
                "beta_deg": beta,
                "report": str(report_path(root, label)),
                "overview": str(video_path(root, label, "overview")),
                "side": str(video_path(root, label, "side")),
                "metrics": metric_line(report),
            }
        )

    policy_root = root / "artifacts" / "onnx"
    exact_policy = policy_root / "phase4b_exact_iter0075.onnx"

    # Phase4 deterministic evidence was video-backed at 15/40/75; fill the
    # two checkpoints that were previously telemetry-only.
    replay("backfill_phase4b_exact_iter0025_beta06", policy_root / "phase4b_exact_iter0025.onnx", 6, "Q0", 12025)
    replay("backfill_phase4b_exact_iter0060_beta06", policy_root / "phase4b_exact_iter0060.onnx", 6, "Q0", 12060)

    # Phase5 requires all three deterministic seeds to be watchable.
    phase5_seeds = {4: (9914, 10014), 6: (9916, 10016), 8: (9918, 10018)}
    for beta, seeds in phase5_seeds.items():
        for seed in seeds:
            replay(f"backfill_phase5_beta{beta:02d}_seed{seed}_video", exact_policy, beta, "Q0", seed)

    # Phase6 explicitly asks for at least two selected-beta and two q0 videos.
    for seed in (10101, 10102):
        replay(f"backfill_phase6_beta08_seed{seed}_video", exact_policy, 8, "Q0", seed)
        replay(f"backfill_phase6_q0_seed{seed}_video", exact_policy, 0, "Q0", seed)

    # Keep the first A2 alpha=1 checkpoint watchable as well.
    replay(
        "backfill_phase7_a2_iter0025_alpha1",
        policy_root / "phase7_a2_iter0025.onnx",
        8,
        "Z074_BETA08",
        10325,
    )

    cont.write_json(root / "evidence_backfill_manifest.json", {"run_root": str(root), "items": manifest})

    # Preserve the short pre-backfill grid, then rebuild from complete videos
    # only so the output duration is not truncated by a fall.
    old_grid = root / "videos" / "comparison_grid.mp4"
    old_copy = root / "videos" / "comparison_grid_initial_short.mp4"
    if old_grid.is_file() and not old_copy.exists():
        shutil.copy2(old_grid, old_copy)

    def item(label: str, title: str, path: Path) -> dict | None:
        report = report_path(root, label)
        if not path.is_file() or path.stat().st_size < 100000:
            return None
        payload = cont.load_json(report, {}) if report.is_file() else {}
        return {"label": title, "path": str(path), "metrics": metric_line(payload)}

    grid_items: list[dict] = []
    candidates = [
        ("phase4b_exact_iter0075_beta06", "A1 exact beta6 iter75", root / "eval/phase4b_exact_iter0075_beta06/videos/phase4b_exact_iter0075_beta06_overview.mp4"),
        ("phase5_beta08_seed1", "A1 selected beta8 seed1", root / "eval/phase5_beta08_seed1/videos/phase5_beta08_seed1_overview.mp4"),
        ("final_q0_retention", "Q0 retention", root / "eval/final_q0_retention/videos/final_q0_retention_overview.mp4"),
        ("backfill_phase7_a2_iter0025_alpha1", "A2 alpha1 iter25", root / "eval/backfill_phase7_a2_iter0025_alpha1/videos/backfill_phase7_a2_iter0025_alpha1_overview.mp4"),
        ("phase7_a2_iter0050_alpha1", "A2 alpha1 iter50", root / "eval/phase7_a2_iter0050_alpha1/videos/phase7_a2_iter0050_alpha1_overview.mp4"),
        ("final_a2_alpha1", "A2 alpha1 iter100", root / "eval/final_a2_alpha1/videos/final_a2_alpha1_overview.mp4"),
    ]
    for label, title, path in candidates:
        value = item(label, title, path)
        if value is not None:
            grid_items.append(value)
    grid = cont.make_comparison_grid(campaign, grid_items)

    final_path = root / "final_report.json"
    final = cont.load_json(final_path, {})
    final.setdefault("evaluations", {})
    final["evidence_backfill"] = {"manifest": str(root / "evidence_backfill_manifest.json"), "items": manifest}
    final["comparison_grid"] = grid
    final["video_items"] = grid_items

    retention_report = cont.load_json(root / "eval/final_q0_retention/final_q0_retention.json", {})
    retention = cont.retention_gate([retention_report])
    final["evaluations"]["q0_retention_gate"] = retention
    final["final_q0_retention_pass"] = bool(retention.get("pass"))

    # Prevent any future legacy PASS from surviving without both gates.
    phase7 = cont.load_json(root / "phase_7_analysis.json", {})
    phase6 = cont.load_json(root / "phase_6_analysis.json", {})
    phase7_observed = phase7.get("OBSERVED", {})
    phase6_observed = phase6.get("OBSERVED", {})
    if final.get("stage_a_status") == "PASS" and not (
        phase7_observed.get("alpha1_pass") and phase6_observed.get("robust_pass") and retention.get("pass")
    ):
        final["stage_a_status"] = "FAIL_UPPER_WORKSPACE_ADAPTATION"
        final["promotable_checkpoint"] = None
        final["promotable_onnx"] = None
    cont.write_json(final_path, final)

    state = cont.load_json(root / "campaign_state.json", {})
    stale_error = state.pop("error", None)
    if stale_error:
        state.setdefault("historical_errors", []).append(stale_error)
    state["final"] = final
    state["posthoc_evidence_audit"] = {
        "retention": retention,
        "comparison_grid": grid,
        "manifest": str(root / "evidence_backfill_manifest.json"),
    }
    state["status"] = "COMPLETE"
    state["next_branch"] = "STOP_NO_STAGE_B_BOX_ATTACH_PUSH"
    cont.write_json(root / "campaign_state.json", state)
    campaign.event("FINAL_EVIDENCE", "COMPLETE", "PASS", "video backfill and q0 retention audit complete")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
