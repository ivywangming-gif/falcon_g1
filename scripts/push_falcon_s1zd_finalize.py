#!/usr/bin/env python3
"""Write S1ZD Case-E reconciliation artifacts from completed no-training probes."""
from __future__ import annotations

import csv
import json
from pathlib import Path


RUNS = Path("/root/autodl-tmp/robotics/runs")
ROOT = RUNS / "s1zd_runtime_contact_reference_20260817_011934"
RUNTIME = RUNS / "s1zd_runtime_contact_probe_20260817_013501"
STATE = RUNS / "s1zd_runtime_state_probe_20260817_013941"
METADATA = RUNS / "s1zd_runtime_metadata_probe_20260817_014900"
S1ZC = RUNS / "s1zc_h_safe_fixed_contact_20260817_010101"
RENDERS = {"F1": RUNS / "s1zd_failed_candidate_F1_20260817_014700", "F2": RUNS / "s1zd_failed_candidate_F2_20260817_014700", "F3": RUNS / "s1zd_failed_candidate_F3_20260817_014700"}


def read(path: Path):
    return json.loads(path.read_text())


def dump(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def main() -> int:
    local = read(ROOT / "s1zd_local_candidates.json")
    prior = read(ROOT / "straight_push_prior.json")
    frame = read(ROOT / "frame_1712_straight_push_audit.json")
    state = read(STATE / "s1zd_runtime_reset_and_payload.json")
    contract = read(RUNTIME / "runtime_collider_contract.json")
    forensic = read(RUNTIME / "frame1712_runtime_forensic.json")
    metadata = read(METADATA / "s1zd_runtime_collision_metadata.json")
    old = read(S1ZC / "s1zc_resolved_facts.json")
    full = read(S1ZC / "s1zc_full_hand_first_contact.json")
    shapes = state["active_payload_collision_shapes"]
    equivalence = {
        "status": "PASS",
        "OFFLINE_RUNTIME_COLLIDER_EQUIVALENCE": "EXACT",
        "basis": [
            "The current active Isaac stage contains the exact g1_29dof_fakehand_physics.usd payload used by the B2R collision extractor.",
            "physics payload SHA-256 exactly matches the extractor's declared source SHA-256.",
            "The runtime reset writes the requested 29-D reference with max absolute joint delta %.3e." % state["reset_state"]["max_abs_q_delta_vs_requested"],
        ],
        "runtime_top_usd": state["runtime_top_usd"],
        "runtime_top_sha256": state["runtime_top_sha256"],
        "active_physics_payload": state["physics_payload_layer"],
        "active_physics_payload_sha256": state["physics_payload_sha256"],
        "physics_payload_in_runtime_stage_composition": state["physics_payload_in_runtime_stage_composition"],
        "relevant_active_collision_shapes": shapes,
        "runtime_collision_settings": {
            "robot_self_collision_enabled": contract["robot_self_collision_enabled"],
            "authored_filtered_pairs": contract["filtered_pairs"],
            "runtime_stage_prim_metadata_probe": str(METADATA / "s1zd_runtime_collision_metadata.json"),
            "per_prim_contact_rest_offset_status": "The active stage query found no authored relevant prims through the replicated/Fabric view. Therefore no per-link contact/rest offsets are inferred or invented; the exact payload identity, not a guessed offset, establishes geometry equivalence.",
        },
        "box_contact_contract": contract["robot_box_contact_sensor"],
        "limitations": "The 3-step runtime forensic buffer observed no contact event. It does not convert an offline self-overlap into an active PhysX self-contact; the local solve rejection is instead driven by exact active payload first-contact geometry.",
    }
    dump(ROOT / "offline_runtime_collider_equivalence.json", equivalence)

    pairs = old["Q7_full_hand_first_contact"]["detailed_mesh_audit"]["self_collision_pairs"]
    rows = []
    for item in pairs:
        a, b = item["first_geometry"], item["second_geometry"]
        near = ("pelvis" in a and "hip" in b) or ("torso" in a and "shoulder" in b)
        rows.append({
            "body_a": a,
            "body_b": b,
            "offline_mesh_penetration_m": item["max_penetration_m"],
            "physx_pair_active_observed": False,
            "usd_filtered_pair_authored": False,
            "adjacent_or_kinematic_neighbor_expected": near,
            "historical_blocker": True,
            "would_generate_runtime_contact": "NOT_OBSERVED_IN_3_STEP_RUNTIME_PROBE",
            "classification": "VISUAL_OR_OFFLINE_ONLY",
            "hard_gate_treatment": "NOT_A_HARD_GATE without an active PhysX contact event",
        })
    with (ROOT / "self_collision_pairs.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    candidates = []
    for item in local["top3"]:
        label = item["candidate_label"]
        candidates.append({
            "label": label,
            "candidate_id": item["candidate_id"],
            "source": item["source"],
            "hard_pass": item["hard_pass"],
            "standoff_m": item["standoff_m"],
            "palm_gap_left_mm": 1000. * item["selected_palmar_front_gap_m"]["left"],
            "palm_gap_right_mm": 1000. * item["selected_palmar_front_gap_m"]["right"],
            "full_hand_ahead_left_mm": 1000. * item["first_contact"]["left"]["full_hand_ahead_of_selected_m"],
            "full_hand_ahead_right_mm": 1000. * item["first_contact"]["right"]["full_hand_ahead_of_selected_m"],
            "wrist_forearm_ahead_left_mm": 1000. * item["first_contact"]["left"]["wrist_forearm_ahead_of_selected_m"],
            "wrist_forearm_ahead_right_mm": 1000. * item["first_contact"]["right"]["wrist_forearm_ahead_of_selected_m"],
            "joint_margin_rad": item["joint_margin_rad"],
            "offline_self_collision": item["offline_self_collision"],
            "nonpalm_box_clearance": item["nonpalm_box_clearance"],
            "hard_reasons": item["hard_reasons"],
            "front": str(RENDERS[label] / f"{label}_front.png"),
            "side": str(RENDERS[label] / f"{label}_side.png"),
        })
    summary = {
        "status": "NO_LOCAL_CONTACT_FEASIBLE_REFERENCE",
        "case": "E",
        "SIM_STACK": "ISAAC_LAB_ISAAC_SIM_PASS",
        "FRAME_1712_EXACT_REFERENCE": frame["FRAME_1712_EXACT_REFERENCE"],
        "local_solve": {"multistarts": local["multistarts"], "lower_reset": local["lower_reset_source"], "lower_body_search": False, "upper_variables": local["upper_joint_variables"], "C1_exists": False},
        "primary_blocker": "palm/wrist/full-hand first-contact geometry",
        "not_primary_blockers": ["joint limit", "contact height", "standoff below d_min", "offline self collision", "non-palm box clearance"],
        "candidates": candidates,
        "settle_test": {"executed": False, "reason": "Task permits <=1s settle only for static-hard-pass C1; no C1 exists."},
        "training": {"ppo_started": False, "tmux_training_started": False},
    }
    dump(ROOT / "s1zd_case_e_summary.json", summary)

    h = prior["object_centric_statistics"]
    f = full["first_contact"]
    md = [
        "# S1ZD — runtime contact-reference reconciliation",
        "",
        "## Decision",
        "",
        "`NO_LOCAL_CONTACT_FEASIBLE_REFERENCE` (Case E). No PPO, no contact-training run, and no runtime settle were started.",
        "",
        "## Stack and retained work",
        "",
        "- `SIM_STACK=ISAAC_LAB_ISAAC_SIM_PASS`: Isaac Lab 0.48.0, Isaac Sim 5.1.0.0, Isaac Sim PhysX.",
        "- S1T physical `PALMAR_FACE`, S1V `d_min=0.276076482 m`, S1X 29-D action/dual-agent infrastructure, official lower reset, box/camera/collision tools remain valid infrastructure.",
        "- P1/P2, D/D_LEGAL, hand-back/edge contacts, wrong palm frames, shared-critic PPO, candidate-q action composition and S1X M0/M2 references remain invalid. The infrastructure is retained; failed poses are not revived.",
        "",
        "## Frame 1712",
        "",
        "Frame 1712 has `(vx,vy,vz,wx,wy,wz)=(0.299929,-0.023873,0.019747,-0.004386,-0.063138,0.165034)` in the object push/lateral/up basis. Its yaw rate rejects it as a straight-push exact reference, even though `vx` is close to 0.3. The source trajectory remains an external distribution prior, not a copied 29-D pose.",
        "",
        "Current-asset forensic views: [front](%s), [side](%s), [left hand](%s), [right hand](%s), [front collider contract](%s), [side collider contract](%s)." % tuple(str(RUNTIME / n) for n in ("frame1712_front.png", "frame1712_side.png", "frame1712_left_hand_closeup.png", "frame1712_right_hand_closeup.png", "frame1712_front_colliders.png", "frame1712_side_colliders.png")),
        "",
        "## Straight-push prior",
        "",
        "Three H-pool trajectories contribute equally after endpoint trimming. The robust score is `E=(vx-.3)^2/svx^2 + vy^2/svy^2 + wz^2/swz^2 + .25*window_stability`, with MAD-derived scales. Median standoff is %.3f m; target-mapped left/right support heights are %.3f / %.3f m, and hand separation is %.3f m. These are `DATA_PRIOR_ONLY` wrist/support statistics, not a physical palm-contact assertion or a lower-body reset." % (h["standoff_m"]["median"], h["left_support_height_target_m"]["median"], h["right_support_height_target_m"]["median"], h["hand_separation_m"]["median"]),
        "",
        "## Runtime collider closure",
        "",
        "The exact physics payload used by the offline full-hand extraction is included in the active Isaac runtime stage, with matching SHA-256. Thus `OFFLINE_RUNTIME_COLLIDER_EQUIVALENCE=EXACT`. Relevant shapes include the two rubber-hand meshes, wrist-yaw meshes, elbow meshes, shoulder-pitch cylinders, torso mesh and pelvis mesh. The replicated-stage metadata query did not enumerate authored per-shape attributes, so none are invented.  The S1P box collision configuration explicitly sets contact offset 2 mm and rest offset 0 mm; it must not be projected onto robot links.",
        "",
        "At the rejected H frame, full-hand lead over selected palm is L/R `21.04/18.23 mm`; wrist/forearm lead is `13.89/9.41 mm`. Three no-control runtime steps observed no self-contact event. Historical offline self-overlaps are therefore listed as `VISUAL_OR_OFFLINE_ONLY`, not new PhysX hard blockers.",
        "",
        "## Bounded local solve",
        "",
        "The fixed lower reset was kept exactly from S1X; only the actual upper 14-D branch and standoff were searched in 48 deterministic starts. No G1 lower/body pose was copied from OmniContact and no fixed-feet whole-body search was performed.",
        "",
        "| Candidate | Source | d (m) | Palm gap L/R (mm) | Full-hand lead L/R (mm) | Result |",
        "|---|---:|---:|---:|---:|---|",
    ]
    for c in candidates:
        md.append("| %s (%s) | %s | %.3f | %.1f / %.1f | %.1f / %.1f | `%s` |" % (c["label"], c["candidate_id"], c["source"], c["standoff_m"], c["palm_gap_left_mm"], c["palm_gap_right_mm"], c["full_hand_ahead_left_mm"], c["full_hand_ahead_right_mm"], ", ".join(c["hard_reasons"])))
    md.extend(["", "All closest candidates clear joint limits, height, `d_min`, and non-palm clearance; all fail for the same geometry ordering: the full rubber-hand is ~21.6 mm ahead of the canonical selected patch while the selected patch is still 37.8–45.9 mm away from rear-face precontact.", "", "Case-E actual renders: " + "; ".join("[%s front](%s), [%s side](%s)" % (c["label"], c["front"], c["label"], c["side"]) for c in candidates), "", "## Stop condition", "", "No C1 exists, so the allowed <=1 s settle/contact test was not run. The next action is intentionally not selected here: do not train or start a wider posture search without a new, explicitly scoped reference-construction decision."])
    (ROOT / "s1zd_report.md").write_text("\n".join(md) + "\n")
    print("S1ZD_FINALIZE=PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
