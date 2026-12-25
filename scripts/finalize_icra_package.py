#!/usr/bin/env python3
"""Write the human-readable handoff for the ICRA package."""
from pathlib import Path
import json

OUT = Path("/root/autodl-tmp/robotics/runs/icra_paper_package_20260911")

def main():
    audit = json.loads((OUT / "FIG3_CANONICAL_SOURCE_AUDIT.json").read_text())
    planner = json.loads((OUT / "TABLE_I_PLANNER_BENCHMARK.json").read_text())
    status = json.loads((OUT / "PACKAGE_STATUS.json").read_text())
    lines = [
        "# ICRA paper package handoff",
        "",
        "This package separates verified evidence from missing experiments. No new PPO training, controller change, physics change, commit, or push was performed.",
        "",
        "## Canonical FIG3 candidate",
        "",
        f"- `EXACT_FIG3_SOURCE_MATCH={audit['EXACT_FIG3_SOURCE_MATCH']}` — no uploaded video binary was present for a hash comparison.",
        f"- `CANDIDATE_FIG3_SOURCE_SELECTED={audit['CANDIDATE_FIG3_SOURCE_SELECTED']}` — metadata matches the supplied 1280×720, 10 fps, 799-frame description.",
        f"- `CANONICAL_RUN_ROOT={audit['CANONICAL_RUN_ROOT']}`",
        f"- `CANONICAL_CHECKPOINT={audit['CHECKPOINT_SHA256']}` (U300)",
        f"- `CANONICAL_SCENE={audit['SCENE_ID']}`",
        f"- `CANONICAL_PLAN={audit['PLANNER_PLAN_FILE']}`",
        "",
        "## Completed evidence",
        "",
        "- `PLANNER_BENCHMARK_COMPLETE=YES`: 100 frozen maps, 3 methods, 5 process timings per map/method, and a common external audit. See `TABLE_I_PLANNER_BENCHMARK.*`.",
        "- `CANONICAL_END_TO_END_FIGURE_COMPLETE=YES (candidate source)`: real RGB frames and runtime telemetry from one continuous successful run.",
        "- `DR_ROBUSTNESS_COMPLETE=YES`: descriptive aggregation of the existing held-out U300 full-DR data; no causal interpretation.",
        "- `FIG2_ACCESS_AWARE_EDGE_MECHANISM.*` includes both frozen-scene counterexample insets.",
        "",
        "## Missing evidence",
        "",
        "- `PLANNER_ABLATION_COMPLETE=NO` and `EXECUTOR_ABLATION_COMPLETE=NO`: no valid 30-paired full-DR physical ablation campaign is present, so Table II/Figure 4 are not fabricated.",
        "- Exact uploaded-video hash match remains unavailable because the upload contained task text only.",
        "",
        "## Planner summary",
        "",
        "| Method | Valid map rate | Median time (s) | p10–p90 time (s) |",
        "|---|---:|---:|---:|",
    ]
    for x in planner["methods"]:
        lines.append(f"| {x['method']} | {x['map_valid_plan_rate']:.3f} | {x['median_wall_time_s']:.4f} | {x['p10_wall_time_s']:.4f}–{x['p90_wall_time_s']:.4f} |")
    lines += ["", "The package status JSON is authoritative for the completion flags."]
    (OUT / "FINAL_PACKAGE_REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    status["final_report"] = str(OUT / "FINAL_PACKAGE_REPORT.md")
    (OUT / "PACKAGE_STATUS.json").write_text(json.dumps(status, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__": main()
