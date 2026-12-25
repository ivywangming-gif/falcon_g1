#!/usr/bin/env python3
"""Bounded three-point q72 reach-distance recovery, static FK/IK only.

Exactly x_B={0.29, 0.30, 0.31} m are checked.  Every point uses only the
accepted CP2C_XB0p34 seed and the immediately preceding q72 attempt as local
seeds.  No height/separation/root sweep, box, contact, dynamics, or training
is present here.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import stage_a_q72_static_refinement as prior


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
PREVIOUS_Q72_RESULT = RUNS / "stage_a_q72_static_refinement_20260809_042509/result.json"
X_VALUES_M = (0.29, 0.30, 0.31)
TARGET_Z_M = 0.72
HALF_SEPARATION_M = 0.18
ROOT_HEIGHT_COMMAND_M = 0.75
BOX_DIMS_M = (1.40, 0.70, 0.80)
Z_TOLERANCE_M = 0.010
POSITION_TOLERANCE_M = 0.025
TOP_CLEARANCE_TOLERANCE_M = 0.010


def load_previous_q72_attempt() -> np.ndarray:
    payload = json.loads(PREVIOUS_Q72_RESULT.read_text())
    q = np.asarray(payload["q72_attempt_full_precision"], dtype=np.float64)
    if q.shape != (14,) or not np.isfinite(q).all():
        raise RuntimeError("PREVIOUS_Q72_ATTEMPT_INVALID")
    return q


def directional_palm_semantics(static: dict) -> bool:
    return bool(all(
        float(np.dot(np.asarray(static[side]["normal_W"], dtype=np.float64), np.asarray([1.0, 0.0, 0.0]))) > 0.0
        and float(np.dot(np.asarray(static[side]["distal_W"], dtype=np.float64), np.asarray([0.0, 0.0, -1.0]))) > 0.0
        for side in ("left", "right")
    ))


def candidate_gate(static: dict, solver_meta: dict) -> dict:
    z_error = {side: float(static[side]["palm_xyz_W"][2] - TARGET_Z_M) for side in ("left", "right")}
    position_error = {side: float(static[side]["position_error_m"]) for side in ("left", "right")}
    clearance = {side: float(BOX_DIMS_M[2] - static[side]["palm_surface_top_z_W"]) for side in ("left", "right")}
    max_z_abs = float(max(abs(value) for value in z_error.values()))
    max_position = float(max(position_error.values()))
    min_clearance = float(min(clearance.values()))
    gate = {
        "solver_success": bool(solver_meta["success"]),
        "joint_limits_pass": bool(static["joint_limits_pass"]),
        "self_collision_pass": not bool(static["self_collision"]),
        "hands_in_front": bool(all(static[side]["hands_in_front"] for side in ("left", "right"))),
        "directional_physical_palm_semantics": directional_palm_semantics(static),
        "z_error_m": z_error,
        "z_abs_max_m": max_z_abs,
        "z_within_0p010_m": bool(max_z_abs <= Z_TOLERANCE_M),
        "position_error_m": position_error,
        "position_residual_max_m": max_position,
        "position_within_0p025_m": bool(max_position <= POSITION_TOLERANCE_M),
        "top_clearance_m": clearance,
        "top_clearance_min_m": min_clearance,
        "top_clearance_each_gt_0p010_m": bool(all(value > TOP_CLEARANCE_TOLERANCE_M for value in clearance.values())),
    }
    gate["pass"] = bool(
        gate["solver_success"]
        and gate["joint_limits_pass"]
        and gate["self_collision_pass"]
        and gate["hands_in_front"]
        and gate["directional_physical_palm_semantics"]
        and gate["z_within_0p010_m"]
        and gate["position_within_0p025_m"]
        and gate["top_clearance_each_gt_0p010_m"]
    )
    return gate


def summarize_candidate(x_b: float, seed_name: str, seed: np.ndarray, q: np.ndarray, local_meta: dict, static: dict, jacobian: dict) -> dict:
    gate = candidate_gate(static, local_meta)
    normal_distal_error = float(max(
        static[side]["palm_normal_error_deg"] for side in ("left", "right")
    ) + max(static[side]["distal_error_deg"] for side in ("left", "right")))
    mean_rho = float(static["mean_rho_extend"])
    max_elbow = float(max(static[side]["elbow_bend_angle_deg"] for side in ("left", "right")))
    result = {
        "x_B_m": float(x_b),
        "seed_name": seed_name,
        "seed_q_14d": seed,
        "q_14d_full_precision": q,
        "local_refinement": local_meta,
        "actual_calibrated_physical_palm_fk": static,
        "jacobian": jacobian,
        "geometry_gate": gate,
        "ranking_diagnostics": {
            "mean_abs_z_error_m": float(np.mean([abs(value) for value in gate["z_error_m"].values()])),
            "min_top_clearance_m": gate["top_clearance_min_m"],
            "normal_plus_distal_max_error_deg": normal_distal_error,
            "mean_rho_extend": mean_rho,
            "max_elbow_angle_deg": max_elbow,
            "jacobian_condition_number": float(jacobian["combined"]["condition_number"]),
            "hand_xyz_mirror_error_m": float(static["hand_xyz_mirror_error_m"]),
            "hand_y_midpoint_abs_m": float(static["hand_y_midpoint_abs_m"]),
            "q_mirror_error_l2_rad": float(static["q_mirror_error_l2_rad"]),
        },
    }
    result["selection_rank"] = [
        0 if gate["pass"] else 1,
        result["ranking_diagnostics"]["mean_abs_z_error_m"],
        -result["ranking_diagnostics"]["min_top_clearance_m"],
        result["ranking_diagnostics"]["normal_plus_distal_max_error_deg"],
        result["ranking_diagnostics"]["mean_rho_extend"],
        result["ranking_diagnostics"]["max_elbow_angle_deg"],
        result["ranking_diagnostics"]["jacobian_condition_number"],
        result["ranking_diagnostics"]["hand_xyz_mirror_error_m"],
    ]
    return result


def run(run_root: Path) -> dict:
    if not PREVIOUS_Q72_RESULT.exists():
        raise RuntimeError(f"PREVIOUS_Q72_RESULT_MISSING:{PREVIOUS_Q72_RESULT}")
    pin, search, calibration, cp2c, G1_29_ArmIK = prior.import_context()
    if prior.sha256(prior.ONNX) != prior.ONNX_SHA256:
        raise RuntimeError("FROZEN_ONNX_SHA_MISMATCH")
    xb_seed = prior.load_xb034_seed()
    previous_q72_seed = load_previous_q72_attempt()
    seeds = (("CP2C_XB0p34_full_precision", xb_seed), ("previous_q72_attempt_full_precision", previous_q72_seed))
    _, meshes = calibration.load_meshes()
    palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}
    patches = search.make_patches(palms)
    settled = json.loads(cp2c.POSE_JSON.read_text())
    T_WB = np.asarray(settled["settled_pelvis_T_WB"], dtype=np.float64)
    pose = {"position_W": T_WB[:3, 3], "rotation_W": T_WB[:3, :3], "T_WB": T_WB}
    solver = G1_29_ArmIK(
        Unit_Test=False,
        Visualization=False,
        robot_config={"ASSET_FILE": str(prior.URDF), "ASSET_ROOT": str(prior.URDF.parent)},
    )
    all_solves, per_x = [], []
    for x_b in X_VALUES_M:
        target = search.make_target(x_b, HALF_SEPARATION_M, TARGET_Z_M, pose, patches)
        local_rows = []
        for seed_name, seed in seeds:
            q, local_meta = prior.solve_one_local_refinement(pin, solver, seed, target, patches, pose, cp2c)
            static = cp2c.static_fk(search, solver, q, patches, pose, palms, target)
            jacobian = prior.jacobian_diagnostic(q, cp2c)
            local_rows.append(summarize_candidate(x_b, seed_name, seed, q, local_meta, static, jacobian))
        local_rows.sort(key=lambda item: tuple(item["selection_rank"]))
        # Keep the per-x selected record detached from ``local_rows``.  The
        # result also retains the local records for audit, so mutating the
        # original selected object here would create a recursive JSON graph.
        selected = dict(local_rows[0])
        selected["candidate_id"] = f"Q72_XB{x_b:.2f}".replace(".", "p")
        selected["target"] = target
        selected["all_local_solves"] = [dict(item) for item in local_rows]
        per_x.append(selected)
        all_solves.extend(local_rows)
    passing = [row for row in per_x if row["geometry_gate"]["pass"]]
    passing.sort(key=lambda item: tuple(item["selection_rank"]))
    selected = passing[0] if passing else None
    status = "PASS" if selected is not None else "FAIL"
    result = {
        "stage": "STAGE_A_Q72_REACH_DISTANCE_RECOVERY",
        "scientific_question": "Does reducing only x_B from 0.34 m to one of {0.29,0.30,0.31} m recover true z=.72 physical-palm geometry without reach-boundary posture?",
        "fixed_contract": {
            "physical_palm_anchor_z_m": TARGET_Z_M,
            "half_separation_m": HALF_SEPARATION_M,
            "root_height_command_m": ROOT_HEIGHT_COMMAND_M,
            "desired_palm_normal_W": [1.0, 0.0, 0.0],
            "desired_distal_W": [0.0, 0.0, -1.0],
            "future_visual_box_dimensions_m": list(BOX_DIMS_M),
            "official_onnx_frozen": str(prior.ONNX),
            "official_onnx_sha256": prior.ONNX_SHA256,
        },
        "allowed_x_B_m": list(X_VALUES_M),
        "seed_contract": {
            "per_x_target_local_solves": len(seeds),
            "only_seed_names": [name for name, _ in seeds],
            "global_ik_search": False,
            "z_sweep": False,
            "separation_sweep": False,
            "root_height_sweep": False,
        },
        "direct_geometry_requirements": {
            "abs_palm_z_error_max_m": Z_TOLERANCE_M,
            "full_position_residual_max_m": POSITION_TOLERANCE_M,
            "future_box_top_clearance_each_gt_m": TOP_CLEARANCE_TOLERANCE_M,
            "joint_limits": True,
            "self_collision": False,
            "hands_in_front": True,
        },
        "per_x_selected_candidates": per_x,
        "all_local_solves": all_solves,
        "selected_q72": selected,
        "Q72_GEOMETRY_STATUS": status,
        "STOCK_Q72_CANARY_STARTED": "NO",
        "TRAINING_STARTED": "NO",
        "physical_box_used": False,
        "contact_started": False,
    }
    prior.write_json(run_root / "result.json", result)
    prior.write_json(run_root / "q72_candidates.json", {"per_x_selected_candidates": per_x, "selected_q72": selected, "Q72_GEOMETRY_STATUS": status})
    lines = ["# Stage A Q72 Reach-Distance Recovery", "", f"Q72_GEOMETRY_STATUS={status}", ""]
    for row in per_x:
        gate = row["geometry_gate"]
        lines.append(
            f"- {row['candidate_id']}: pass={gate['pass']}; seed={row['seed_name']}; "
            f"zabs={gate['z_abs_max_m']:.6f} m; pos={gate['position_residual_max_m']:.6f} m; "
            f"clearance={gate['top_clearance_min_m']:.6f} m; rho={row['ranking_diagnostics']['mean_rho_extend']:.6f}; "
            f"condition={row['ranking_diagnostics']['jacobian_condition_number']:.3f}"
        )
    lines += ["", "No box/contact/dynamics/training was started by this static solver."]
    (run_root / "summary.md").write_text("\n".join(lines) + "\n")
    return result


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=RUNS / f"stage_a_q72_reach_distance_recovery_{stamp}")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    result = run(run_root)
    print(f"RUN_ROOT={run_root}")
    print(f"Q72_GEOMETRY_STATUS={result['Q72_GEOMETRY_STATUS']}")
    if result["selected_q72"] is not None:
        print("SELECTED_Q72=" + json.dumps(prior.clean(result["selected_q72"]["q_14d_full_precision"])))
    print("STOCK_Q72_CANARY_STARTED=NO")
    print("TRAINING_STARTED=NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
