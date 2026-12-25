#!/usr/bin/env python3
"""Assemble the Stage A0 audit from existing static and q0 run artifacts.

This is deliberately a read/aggregate-only finalizer: it launches no Isaac
simulation, no IK, no policy inference, and no training.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any


NAMES = ("BETA00", "BETA04", "BETA06", "BETA08")
Q72_TOLERANCE_M = 0.010  # inherited Stage-A Q72 provisional geometry criterion
PHYSICAL_AXIS_TOLERANCE_DEG = 10.0  # existing physical-palm semantic gate


def load(path: Path) -> dict[str, Any]:
    with path.open() as f:
        return json.load(f)


def f(value: float, digits: int = 4) -> str:
    return f"{float(value):.{digits}f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()

    preliminary = load(root / "stage_a0_static_preliminary.json")
    rendered = load(root / "stage_a0_static_render.json")
    q0 = load(root / "q0_dynamic_leg_clearance" / "q0_dynamic_leg_clearance.json")
    standoff = load(root / "frozen_feet_box_standoff.json")
    stock = load(root / "stock_torso_command_audit.json")

    baseline = q0["CURRENT_STANDOFF_DYNAMIC_CLEARANCE_BASELINE"]
    candidates: list[dict[str, Any]] = []

    for name, source in zip(NAMES, preliminary["candidates_pre_render"], strict=True):
        usd = rendered["candidate_usd_static_measurements"][name]
        left = usd["physical_palm"]["left"]
        right = usd["physical_palm"]["right"]
        pin_left = source["pinocchio_physical_palm_fk"]["left"]
        pin_right = source["pinocchio_physical_palm_fk"]["right"]
        jac = source["jacobian"]["combined"]
        force_l = source["force_audit"]["per_hand"]["left"]["strict_eq34_chain_with_shared_waist"]
        force_r = source["force_audit"]["per_hand"]["right"]["strict_eq34_chain_with_shared_waist"]
        support = usd["support_polygon"]
        groups = usd["group_min_signed_distance_to_box_m"]
        nonpalm = usd["nonphysical_palm_body_min_signed_distance"]

        max_height_error = max(
            abs(left["anchor_xyz_world_m"][2] - 0.72),
            abs(right["anchor_xyz_world_m"][2] - 0.72),
        )
        max_residual = max(left["position_residual_m"], right["position_residual_m"])
        max_orientation_error = max(
            left["normal_error_deg"],
            right["normal_error_deg"],
            left["distal_error_deg"],
            right["distal_error_deg"],
        )
        patch_inside = (
            min(left["palm_patch_bottom_z_m"], right["palm_patch_bottom_z_m"]) >= 0.0
            and max(left["palm_patch_top_z_m"], right["palm_patch_top_z_m"]) <= 0.80
        )
        frozen_preserved = usd["d_foot_box_candidate_m"] >= standoff["d_foot_box_current_m"] - 1e-9
        q72_height_pass = max_height_error <= Q72_TOLERANCE_M
        semantic_pass = max_orientation_error <= PHYSICAL_AXIS_TOLERANCE_DEG and bool(
            left["hands_in_front_of_pelvis"] and right["hands_in_front_of_pelvis"]
        )
        nonpalm_pass = nonpalm["signed_distance_m"] > 0.0
        support_pass = bool(support["valid"] and support["com_inside_polygon"])
        limits_pass = bool(source["joint_limits_pass"] and source["self_collision_pass"])
        static_hard_pass = all(
            (frozen_preserved, q72_height_pass, patch_inside, semantic_pass, nonpalm_pass, support_pass, limits_pass)
        )
        f_support_proxy = source["mass_kg"] * 9.81 * support["rear_margin_m"] / 0.72

        reasons: list[str] = []
        if not q72_height_pass:
            reasons.append("palm_height_not_within_inherited_Q72_10mm_criterion")
        if not semantic_pass:
            reasons.append("physical_palm_semantics_not_within_existing_10deg_gate")
        if not nonpalm_pass:
            reasons.append(f"nonphysical_{nonpalm['link_name']}_intersects_box")
        if not patch_inside:
            reasons.append("palm_patch_not_inside_box_vertical_range")
        if not frozen_preserved:
            reasons.append("frozen_foot_box_standoff_shortened")
        if not support_pass:
            reasons.append("com_not_inside_support_polygon")
        if not limits_pass:
            reasons.append("joint_limit_or_self_collision")

        candidates.append(
            {
                "candidate": name,
                "beta_deg": source["beta_deg"],
                "waist_pitch_rad": source["waist_pitch_joint_rad"],
                "full_q_29d": source["full_q_29d"],
                "upper_q_14d": source["upper_q_14d"],
                "shoulder_forward_displacement_m": source["shoulder_forward_displacement_relative_beta0_m"],
                "physical_palm": {"left": left, "right": right},
                "max_palm_height_error_m": max_height_error,
                "max_palm_position_residual_m": max_residual,
                "max_palm_orientation_error_deg": max_orientation_error,
                "F_forward_LR_N": [pin_left["F_forward"], pin_right["F_forward"]],
                "rho_extend_LR": [pin_left["rho_extend"], pin_right["rho_extend"]],
                "elbow_geometric_angle_LR_deg": [
                    pin_left["elbow_geometric_angle_deg"],
                    pin_right["elbow_geometric_angle_deg"],
                ],
                "jacobian": {
                    "sigma_min": jac["sigma_min"],
                    "sigma_max": jac["sigma_max"],
                    "condition_number": jac["condition_number"],
                },
                "box_group_min_signed_distance_m": {k: v["signed_distance_m"] for k, v in groups.items()},
                "nonphysical_palm_box_min": nonpalm,
                "foot_box_standoff_m": usd["d_foot_box_candidate_m"],
                "frozen_standoff_delta_m": usd["frozen_standoff_delta_m"],
                "support_polygon": support,
                "F_support_back_proxy_N": f_support_proxy,
                "F_back_reaction_capacity_LR_N": [
                    force_l["back_reaction_capacity_N"],
                    force_r["back_reaction_capacity_N"],
                ],
                "F_back_limiting_joint_LR": [force_l["limiting_joint"], force_r["limiting_joint"]],
                "force_audit_provenance": source["force_audit"]["official_source_behavior"],
                "gate": {
                    "frozen_standoff_preserved": frozen_preserved,
                    "palm_height_within_inherited_Q72_10mm": q72_height_pass,
                    "palm_patch_inside_box_vertical_range": patch_inside,
                    "physical_palm_semantics_existing_10deg": semantic_pass,
                    "joint_limits_and_self_collision": limits_pass,
                    "nonpalm_body_box_clearance_positive": nonpalm_pass,
                    "com_inside_support_polygon": support_pass,
                    "static_hard_pass": static_hard_pass,
                },
                "static_fail_reasons": reasons,
            }
        )

    # Dynamic leg clearance is a stage-wide non-sacrificable prerequisite; no
    # beta rollouts are allowed because the released stock policy has no
    # supported nonzero waist command.
    viable = [c for c in candidates if c["gate"]["static_hard_pass"] and baseline["clearance_pass"]]
    pareto = []
    # With any viable candidates, preserve only nondominated ones using the
    # requested directions. This branch is intentionally not reached for this
    # audit, but documents the deterministic selection rule.
    for candidate in viable:
        dominated = False
        for other in viable:
            if other is candidate:
                continue
            a = (
                other["max_palm_position_residual_m"] <= candidate["max_palm_position_residual_m"],
                max(other["rho_extend_LR"]) <= max(candidate["rho_extend_LR"]),
                other["jacobian"]["condition_number"] <= candidate["jacobian"]["condition_number"],
                other["nonphysical_palm_box_min"]["signed_distance_m"] >= candidate["nonphysical_palm_box_min"]["signed_distance_m"],
                min(other["F_back_reaction_capacity_LR_N"]) >= min(candidate["F_back_reaction_capacity_LR_N"]),
                other["F_support_back_proxy_N"] >= candidate["F_support_back_proxy_N"],
            )
            strictly = (
                other["max_palm_position_residual_m"] < candidate["max_palm_position_residual_m"]
                or max(other["rho_extend_LR"]) < max(candidate["rho_extend_LR"])
                or other["jacobian"]["condition_number"] < candidate["jacobian"]["condition_number"]
                or other["nonphysical_palm_box_min"]["signed_distance_m"] > candidate["nonphysical_palm_box_min"]["signed_distance_m"]
                or min(other["F_back_reaction_capacity_LR_N"]) > min(candidate["F_back_reaction_capacity_LR_N"])
                or other["F_support_back_proxy_N"] > candidate["F_support_back_proxy_N"]
            )
            if all(a) and strictly:
                dominated = True
                break
        if not dominated:
            pareto.append(candidate)
    pareto = sorted(
        pareto,
        key=lambda c: (
            c["max_palm_position_residual_m"],
            max(c["rho_extend_LR"]),
            c["jacobian"]["condition_number"],
        ),
    )[:2]

    status = "PASS_CANDIDATE_FOUND" if pareto else "NO_GOOD_CANDIDATE"
    if not baseline["clearance_pass"]:
        recommendation = (
            "STOP: at the frozen standoff, matched q0 WALK collision-mesh clearance is already negative; "
            "a waist-only arm posture cannot preserve dynamic leg clearance. Do not train or extend beta."
        )
    else:
        recommendation = "STOP: no beta passes every static physical-palm and non-palm-clearance requirement."

    output = {
        "stage": preliminary["stage"],
        "run_root": str(root),
        "training_started": False,
        "new_ik_or_dynamic_rollouts_started_by_finalizer": False,
        "frozen_feet_box_standoff": standoff,
        "q0_dynamic_leg_clearance_baseline": baseline,
        "q0_side_video": q0["side_video"],
        "stock_torso_command_audit": stock,
        "STOCK_TORSO_LEAN_COMMAND": preliminary["STOCK_TORSO_LEAN_COMMAND"],
        "candidate_images": rendered["candidate_images"],
        "torso_lean_candidates_grid": {
            "png": rendered["torso_lean_candidates_grid_png"],
            "mp4": rendered["torso_lean_candidates_grid_mp4"],
        },
        "criteria_provenance": {
            "q72_height_tolerance_m": Q72_TOLERANCE_M,
            "q72_height_tolerance_note": "Inherited from the immediately preceding Stage-A Q72 provisional geometry requirement.",
            "physical_axis_tolerance_deg": PHYSICAL_AXIS_TOLERANCE_DEG,
            "physical_axis_tolerance_note": "Existing physical-palm hard semantic gate reused; not newly invented.",
            "support_proxy_note": "m*g*(x_com-x_support_rear)/0.72; comparative only, not a dynamic guarantee or FALCON official metric.",
        },
        "candidates": candidates,
        "pareto_candidates": pareto,
        "recommended_candidate": pareto[0]["candidate"] if pareto else None,
        "recommendation": recommendation,
        "STAGE_A0_POSTURE_STATUS": status,
    }

    out_json = root / "stage_a0_final_summary.json"
    out_json.write_text(json.dumps(output, indent=2) + "\n")

    csv_fields = [
        "candidate", "beta_deg", "waist_pitch_rad", "palm_z_L_m", "palm_z_R_m",
        "max_height_error_m", "max_residual_m", "max_orientation_error_deg", "rho_L", "rho_R",
        "elbow_L_deg", "elbow_R_deg", "jacobian_condition", "nonpalm_min_m", "nonpalm_link",
        "standoff_m", "standoff_delta_m", "support_min_margin_m", "F_back_min_N",
        "F_support_back_proxy_N", "static_hard_pass", "static_fail_reasons",
    ]
    with (root / "stage_a0_four_beta_table.csv").open("w", newline="") as f_csv:
        writer = csv.DictWriter(f_csv, fieldnames=csv_fields)
        writer.writeheader()
        for c in candidates:
            p = c["physical_palm"]
            writer.writerow(
                {
                    "candidate": c["candidate"],
                    "beta_deg": c["beta_deg"],
                    "waist_pitch_rad": c["waist_pitch_rad"],
                    "palm_z_L_m": p["left"]["anchor_xyz_world_m"][2],
                    "palm_z_R_m": p["right"]["anchor_xyz_world_m"][2],
                    "max_height_error_m": c["max_palm_height_error_m"],
                    "max_residual_m": c["max_palm_position_residual_m"],
                    "max_orientation_error_deg": c["max_palm_orientation_error_deg"],
                    "rho_L": c["rho_extend_LR"][0],
                    "rho_R": c["rho_extend_LR"][1],
                    "elbow_L_deg": c["elbow_geometric_angle_LR_deg"][0],
                    "elbow_R_deg": c["elbow_geometric_angle_LR_deg"][1],
                    "jacobian_condition": c["jacobian"]["condition_number"],
                    "nonpalm_min_m": c["nonphysical_palm_box_min"]["signed_distance_m"],
                    "nonpalm_link": c["nonphysical_palm_box_min"]["link_name"],
                    "standoff_m": c["foot_box_standoff_m"],
                    "standoff_delta_m": c["frozen_standoff_delta_m"],
                    "support_min_margin_m": c["support_polygon"]["minimum_static_support_margin_m"],
                    "F_back_min_N": min(c["F_back_reaction_capacity_LR_N"]),
                    "F_support_back_proxy_N": c["F_support_back_proxy_N"],
                    "static_hard_pass": c["gate"]["static_hard_pass"],
                    "static_fail_reasons": ";".join(c["static_fail_reasons"]),
                }
            )

    lines = [
        "# STAGE_A0_DYNAMIC_AWARE_PUSHING_POSTURE_AUDIT",
        "",
        f"STAGE_A0_POSTURE_STATUS={status}",
        f"Frozen foot-box standoff: {f(standoff['d_foot_box_current_m'], 6)} m.",
        "",
        "## q0 dynamic leg-clearance baseline",
        "",
        f"WALK {baseline['walk_window_s']} s; c_leg_q0={f(baseline['c_leg_q0_m'], 6)} m; clearance_pass={baseline['clearance_pass']}.",
        f"foot={f(baseline['foot_min']['signed_distance_m'], 6)} m, knee/shin={f(baseline['knee_shin_min']['signed_distance_m'], 6)} m, thigh={f(baseline['thigh_min']['signed_distance_m'], 6)} m, pelvis={f(baseline['pelvis_min']['signed_distance_m'], 6)} m.",
        "",
        "## Four-beta table",
        "",
        "|candidate|beta|palm z L/R (m)|max residual (m)|max orient (deg)|rho L/R|elbow L/R (deg)|cond|non-palm min (m)|Fback min (N)|support proxy (N)|hard pass|",
        "|---|---:|---|---:|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for c in candidates:
        p = c["physical_palm"]
        lines.append(
            "|{name}|{beta:.0f}|{zl}/{zr}|{res}|{orient}|{rho_l}/{rho_r}|{el_l}/{el_r}|{cond}|{nonpalm}|{fback}|{proxy}|{passed}|".format(
                name=c["candidate"], beta=c["beta_deg"],
                zl=f(p["left"]["anchor_xyz_world_m"][2]), zr=f(p["right"]["anchor_xyz_world_m"][2]),
                res=f(c["max_palm_position_residual_m"]), orient=f(c["max_palm_orientation_error_deg"], 2),
                rho_l=f(c["rho_extend_LR"][0], 6), rho_r=f(c["rho_extend_LR"][1], 6),
                el_l=f(c["elbow_geometric_angle_LR_deg"][0], 2), el_r=f(c["elbow_geometric_angle_LR_deg"][1], 2),
                cond=f(c["jacobian"]["condition_number"], 3), nonpalm=f(c["nonphysical_palm_box_min"]["signed_distance_m"], 6),
                fback=f(min(c["F_back_reaction_capacity_LR_N"]), 2), proxy=f(c["F_support_back_proxy_N"], 2),
                passed="YES" if c["gate"]["static_hard_pass"] else "NO",
            )
        )
    lines.extend(["", "## Decision", "", recommendation, ""])
    (root / "stage_a0_final_report.md").write_text("\n".join(lines))
    print(out_json)


if __name__ == "__main__":
    main()
