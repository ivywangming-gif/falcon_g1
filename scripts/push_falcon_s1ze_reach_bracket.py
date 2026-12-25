#!/usr/bin/env python3
"""S1ZE's one permitted reach-necessary standoff bracket; no new DoF."""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
STATIC = RUNS / "s1ze_one_legal_push_posture_static_20260817_021000"
S1ZD = RUNS / "s1zd_runtime_contact_reference_20260817_011934"
for entry in (REPO / "src", REPO / "scripts", FALCON):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

parser = argparse.ArgumentParser()
parser.add_argument("--run-root", required=True, type=Path)
args = parser.parse_args()
root = args.run_root.resolve()
root.mkdir(parents=True, exist_ok=False)

from push_falcon_s1ze_direct_palm_solve import D_MIN, data_orientation, select_snapshots, solve, rank_key, dump
from push_falcon_s1w_attach import context_from_frozen_geometry
import b2r_contact_geometry_closure as b2r

base = json.loads((STATIC / "s1ze_direct_palm_solve.json").read_text())
prior = json.loads((S1ZD / "straight_push_prior.json").read_text())["object_centric_statistics"]
snapshots = {item["snapshot_id"]: item for item in select_snapshots(root)}
families = {"O1_DATA_ORIENTATION": data_orientation(), "O2_FINGERS_DOWN_PALM": {"left": np.asarray((0., 0., -1.)), "right": np.asarray((0., 0., -1.))}}

# The first solve proves a 13–17cm selected-palm reach residual at data-prior
# distance.  These three values are not a new sweep: they are the exact safe
# endpoint, its midpoint, and the lower H-prior representative.
d_values = {"d_min": D_MIN, "mid_safe_to_prior_p10": .5 * (D_MIN + float(prior["standoff_m"]["p10"])), "prior_p10": float(prior["standoff_m"]["p10"])}
anchors = []
for family in families:
    rows = [item for item in base["all_candidate_summary"] if item["orientation_family"] == family]
    rows.sort(key=lambda x: (x["objective"], x["snapshot_id"], x["height_level"]))
    anchors.extend(rows[:2])
if len(anchors) != 4:
    raise RuntimeError("S1ZE_REACH_BRACKET_ANCHOR_CONTRACT")
ctx = context_from_frozen_geometry(); bctx = b2r.load_sources(); rows = []
for anchor in anchors:
    snap = snapshots[anchor["snapshot_id"]]
    for d_name, d in d_values.items():
        item = solve(ctx, bctx, snap, anchor["orientation_family"], families[anchor["orientation_family"]], anchor["height_level"], anchor["separation_level"], d)
        item["reach_bracket_level"] = d_name
        item["reach_bracket_reason"] = "stage-1 selected-palm residual at H-prior standoff exceeded 0.13m; this 3-point bracket is the only permitted reach-necessary fallback"
        rows.append(item)
rows.sort(key=rank_key)
for n, row in enumerate([x for x in rows if x["hard_pass"]][:3], 1):
    row["candidate_label"] = f"C{n}"
counter = Counter(reason for row in rows for reason in row["hard_reasons"])
result = {"status": "PASS" if any(row["hard_pass"] for row in rows) else "FAIL", "new_solves": len(rows), "total_s1ze_static_solves": int(base["solve_count"]["total"]) + len(rows), "d_values_m": d_values, "anchors": anchors, "candidates": [x for x in rows if x["hard_pass"]][:3], "closest_failed": [x for x in rows if not x["hard_pass"]][:3], "failure_histogram": dict(counter), "all_candidate_summary": [{key: row[key] for key in ("snapshot_id", "source_s1v_frame", "orientation_family", "height_level", "separation_level", "reach_bracket_level", "standoff_m", "hard_pass", "hard_reasons", "minimum_illegal_clearance_m", "joint_margin_rad", "prior_distance", "objective")} for row in rows]}
dump(root / "s1ze_reach_necessary_bracket.json", result)
print("RUN_ROOT=" + str(root)); print("S1ZE_REACH_BRACKET_STATIC_CANDIDATES=" + str(sum(row["hard_pass"] for row in rows)))
