#!/usr/bin/env python3
"""S1ZE evidence-only final report writer; it never runs simulation or PPO."""
from __future__ import annotations

import json
from pathlib import Path

RUNS = Path("/root/autodl-tmp/robotics/runs")
ROOT = RUNS / "s1ze_one_legal_push_posture_20260817_020300"
STATIC = RUNS / "s1ze_one_legal_push_posture_static_20260817_021000"
REACH = RUNS / "s1ze_one_legal_push_posture_reach_20260817_021500"


def read(path: Path): return json.loads(path.read_text())


surface = read(ROOT / "s1ze_leading_surface_audit.json")
direct = read(STATIC / "s1ze_direct_palm_solve.json")
reach = read(REACH / "s1ze_reach_necessary_bracket.json")
combined = {}
for source in (direct["failure_histogram"], reach["failure_histogram"]):
    for key, value in source.items(): combined[key] = combined.get(key, 0) + value
records = surface["LEADING_REGION_CLASSIFICATION"]
short = []
for record in records:
    short.append({key: record[key] for key in ("candidate", "candidate_id", "side", "classification", "classification_reason", "leading_vertex_index", "leading_triangle_index", "leading_s1t_palm_frame_m", "leading_world_m", "facet_normal_angle_to_canonical_deg", "mesh_connected_to_seed_component", "crosses_sharp_ridge", "full_hand_ahead_of_selected_mm", "leading_gap_to_rear_mm")})
summary = {"S1ZE_LEGAL_PUSH_POSTURE": "FAIL", "RUN_ROOT": str(ROOT), "PALMAR_REGION_REPAIR": surface["PALMAR_REGION_REPAIR"], "leading_region_classification": short, "direct_palm_solve_count": direct["solve_count"]["total"] + reach["new_solves"], "gait_snapshot_count": direct["gait_snapshot_count"], "static_candidate_count": 0, "runtime_test": {"executed": False, "reason": "No static hard-pass C1 exists."}, "failure_histogram": combined, "primary_blocker": "PALM_NOT_FIRST: the frozen S1T selected patch remains behind a disconnected HAND_EDGE collision facet even at the reach-necessary d_min bracket.", "next_single_recommendation": "Before any new posture or training experiment, perform one bounded hand-collider/semantic-seam audit of this disconnected leading HAND_EDGE; do not enlarge PALMAR_SUPPORT_REGION without a physical-continuity proof."}
(ROOT / "s1ze_final_status.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
lines = [
    "# S1ZE — one legal straight-push posture closure", "",
    "## Decision", "", "`S1ZE_LEGAL_PUSH_POSTURE=FAIL`. No PPO, runtime contact test, or dynamic push was run because no static C1 passed.", "",
    "## 21-mm leading-surface closure", "",
    "All six S1ZD F1/F2/F3 leading points are `HAND_EDGE`, not a connected extension of the frozen S1T selected patch. The left leading vertex is mesh vertex 136271 / triangle 45423; the right is vertex 1841 / triangle 613 (F3 right triangle 614). Their facet normal is only 6.8–7.3° from the canonical palmar normal, but each lies outside the selected patch's mesh-connected co-oriented component and crosses a sharp ridge/component boundary. Therefore `PALMAR_REGION_REPAIR=NOT_APPLICABLE`.", "",
    "This is an important distinction: normal alignment alone is insufficient. S1ZE required connectivity without crossing a ridge; the leading facet fails that requirement and remains illegal.", "",
    "Surface evidence: [F1 left](%s), [F1 right](%s), [F1 front](%s), [F1 side](%s)." % tuple(str(ROOT / name) for name in ("F1_left_surface_label.png", "F1_right_surface_label.png", "F1_front_surface_label.png", "F1_side_surface_label.png")), "",
    "## Real S1V gait snapshots and direct-palm solve", "",
    "Eight deterministic steady frames from the recorded official `vx=0.3` gait were used. Lower 15-D q, pelvis/root and foot poses were frozen per frame; only upper 14-D joints moved. O1 derives only physical hand orientation directions from the H data prior; O2 is canonical fingers-down palm; O3 was correctly omitted because no surviving own-work pushing orientation exists.", "",
    "The first hierarchical pass used 80 solves at prior-derived `d`, height and separation values. Because selected-palm residual remained 13–17 cm at H-prior standoff, the only permitted 12-solve reach bracket used `d_min`, midpoint and H-p10 standoff. Total: 92 upper-only solves, below the 200 cap.", "",
    "| Result | Count |", "|---|---:|", "| Static legal C1/C2/C3 | 0 |", "| Left PALM_NOT_FIRST | %d / 92 |" % combined.get("LEFT_PALM_NOT_FIRST", 0), "| Right PALM_NOT_FIRST | %d / 92 |" % combined.get("RIGHT_PALM_NOT_FIRST", 0), "| Selected palm not 0–2 mm precontact, each side | %d / 92 |" % combined.get("LEFT_SELECTED_PALM_NOT_0_TO_2MM_PRECONTACT", 0), "",
    "At the closest reach-necessary row (`G1`, S1V frame 114, O1, `d=d_min`), selected-patch gaps were L/R `49.9/26.9 mm`; the full rubber hand was still L/R `20.4/18.7 mm` ahead of that selected patch. Thus the first-contact ordering remains illegal before any controller or force question arises.", "",
    "Artifacts: [gait snapshots](%s), [80-solve audit](%s), [12-solve reach bracket](%s), [failure histogram](%s)." % (STATIC / "s1v_gait_snapshots.csv", STATIC / "s1ze_direct_palm_solve.json", REACH / "s1ze_reach_necessary_bracket.json", STATIC / "s1ze_failure_histogram.json"), "",
    "## Stop condition", "", "No static C1 exists. Consequently no C1 front/side/hand/collider images and no C1 runtime videos exist; generating a runtime test would violate the S1ZE gate.", "", "The sole next recommendation is to perform a bounded physical hand-collider / semantic-seam audit of the disconnected leading `HAND_EDGE`. Do not train, expand the legal region, or search another posture family until that surface is either physically justified or ruled out.",
]
(ROOT / "s1ze_report.md").write_text("\n".join(lines) + "\n")
print("S1ZE_FINALIZE=PASS")
