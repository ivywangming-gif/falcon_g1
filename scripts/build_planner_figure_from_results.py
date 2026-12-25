#!/usr/bin/env python3
"""Render the Figure 3 plot from the completed, immutable planner CSV."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = Path("/root/autodl-tmp/robotics/runs/icra_paper_package_20260911")
CSV = OUT / "planner_benchmark" / "TABLE_I_PLANNER_BENCHMARK.csv"
METHODS = ["BOX_FIRST_POST_HOC", "TARGET_STANCE_ONLY", "FULL_ACCESS_AWARE"]
LABELS = ["BOX-FIRST\nPOST-HOC", "TARGET-STANCE\nONLY", "FULL\nACCESS-AWARE"]
COLORS = ["#dc2626", "#d97706", "#16803c"]
FAMILIES = ["sparse_clutter", "stance_critical", "connectivity_critical", "mixed_doorway_clutter"]
FAMILY_LABELS = ["sparse", "stance\ncritical", "connectivity\ncritical", "mixed\ndoorway"]

def main():
    rows = list(csv.DictReader(CSV.open()))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.8), dpi=220,
                             gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(FAMILIES)); width = .24
    for j, (method, label, color) in enumerate(zip(METHODS, LABELS, COLORS)):
        vals = []
        for fam in FAMILIES:
            rr = [r for r in rows if r["method"] == method and r["family"] == fam]
            vals.append(np.mean([r["valid_executable_plan"].lower() == "true" for r in rr]))
        axes[0].bar(x + (j - 1) * width, vals, width, label=label, color=color)
        for xx, vv in zip(x + (j - 1) * width, vals):
            axes[0].text(xx, vv + .025, f"{vv:.2f}", ha="center", va="bottom", fontsize=7)
    axes[0].set_xticks(x, FAMILY_LABELS); axes[0].set_ylim(0, 1.12)
    axes[0].set_ylabel("valid executable plan rate")
    axes[0].set_title("Frozen maps by family")
    axes[0].legend(fontsize=8, frameon=False, loc="lower left")
    axes[0].grid(axis="y", alpha=.2)
    data = []
    for method in METHODS:
        data.append([float(r["planning_time_s"]) for r in rows if r["method"] == method and r["valid_executable_plan"].lower() == "true"])
    bp = axes[1].boxplot(data, patch_artist=True, showfliers=False)
    for patch, color in zip(bp["boxes"], COLORS): patch.set_facecolor(color); patch.set_alpha(.75)
    axes[1].set_xticks(range(1, 4), LABELS); axes[1].set_yscale("log")
    axes[1].set_ylabel("planning wall time (s), valid cases")
    axes[1].set_title("Runtime distribution")
    axes[1].grid(axis="y", alpha=.2)
    fig.suptitle("Figure 3 — access-aware planner benchmark (100 frozen maps)", fontsize=14)
    fig.tight_layout()
    for suffix, kwargs in [(".png", {"dpi": 320}), (".pdf", {}), (".svg", {})]:
        fig.savefig((OUT / "FIG3_PLANNER_BENCHMARK").with_suffix(suffix), bbox_inches="tight", **kwargs)
        fig.savefig((OUT / "planner_benchmark" / "FIG3_PLANNER_BENCHMARK").with_suffix(suffix), bbox_inches="tight", **kwargs)
    plt.close(fig)

if __name__ == "__main__": main()
