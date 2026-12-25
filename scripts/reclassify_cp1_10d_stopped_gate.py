#!/usr/bin/env python3
"""Reclassify a stopped CP1.10D short gate against its paired A0 census."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

from run_cp1_10d_campaign import (
    REPORT_ROOT,
    anchor_checks,
    atomic_json,
    census_rows,
    load_json,
    stand_safety_gate,
)


def reclassify(run_root: Path, baseline_census_path: Path) -> dict:
    run_root = run_root.resolve()
    baseline_census_path = baseline_census_path.resolve()
    state_path = run_root / "status.json"
    state = load_json(state_path)
    if state.get("status") != "ANCHOR_PRESERVATION_FAIL":
        raise RuntimeError("campaign is not stopped at ANCHOR_PRESERVATION_FAIL")
    if state.get("worker_pid") is not None:
        raise RuntimeError("campaign still has an active worker")
    failed_gate = state.get("failed_gate")
    if not isinstance(failed_gate, dict):
        raise RuntimeError("stopped campaign has no failed gate")
    if failed_gate.get("type") != "SHORT_DETERMINISTIC_GATE":
        raise RuntimeError("only a stopped short deterministic gate may be reclassified")

    census = load_json(Path(failed_gate["census"]))
    paired_baseline_census = load_json(baseline_census_path)
    anchors = anchor_checks(
        census,
        census_rows(paired_baseline_census),
        full=False,
        baseline_source=str(baseline_census_path),
    )
    stand_safety = stand_safety_gate(census, state["stage"])
    if anchors["status"] != "FAIL":
        raise RuntimeError(
            "paired baseline changes the gate to PASS; explicit campaign review is required"
        )

    corrected_gate = dict(failed_gate)
    corrected_gate["baseline_census"] = str(baseline_census_path)
    corrected_gate["anchor_preservation"] = anchors
    corrected_gate["stand_safety"] = stand_safety
    corrected_gate["reclassified_offline"] = True

    stage = state["stage"]
    stage_path = REPORT_ROOT / f"stage_{stage}.json"
    stage_report = load_json(stage_path)
    stage_report["gates"] = [
        corrected_gate
        if gate.get("iteration") == corrected_gate.get("iteration")
        else gate
        for gate in stage_report.get("gates", [])
    ]
    stage_report["failed_gate"] = corrected_gate
    stage_report["short_A0_baseline"] = str(baseline_census_path)
    stage_report["status"] = "ANCHOR_PRESERVATION_FAIL"
    atomic_json(stage_path, stage_report)

    state["failed_gate"] = corrected_gate
    state["reclassified_offline"] = True
    state["reclassified_at_unix"] = time.time()
    atomic_json(state_path, state)
    return {
        "status": "ANCHOR_PRESERVATION_FAIL",
        "stage": stage,
        "iteration": corrected_gate["iteration"],
        "baseline_census": str(baseline_census_path),
        "anchor_preservation": anchors,
        "stand_safety": stand_safety,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--baseline-census", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            reclassify(args.run_root, args.baseline_census),
            indent=2,
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
