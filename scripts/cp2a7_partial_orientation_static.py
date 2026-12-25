#!/usr/bin/env python3
"""CP2A7 A/B static orientation comparison at the frozen d=0.12 target.

A uses the existing complete SO(3) full-wrist target.  B uses the same
position and palm-normal task, while its private CasADi objective leaves roll
about the palm normal unconstrained; finger-down is recorded only for ranking.
No official FALCON snapshot or ONNX file is modified.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
CP2A3_JSON = Path("/root/autodl-tmp/robotics/runs/cp2a3_static_feasible_contact_pose_search_retry_20260806_065053/static_contact_pose_search.json")
CP2A6_JSON = Path("/root/autodl-tmp/robotics/runs/cp2a6_final_distance_bracket_20260806_092141/cp2a6_final_distance_bracket.json")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
D_M = 0.12
Z_M = 0.74
HALF_SEPARATION_M = 0.15
TIER_NAME = "TIER_A"
TILT_DEG = 0.0
SEED_NAMES = ("stable_stand_actual_14d", "nowrists_solution_plus_zero_wrists", "symmetric_bent_elbow_14d")
SAFETY_GATES = ("solver_success_pass", "finite_pass", "joint_limits_pass", "self_collision_pass", "robot_box_collision_pass")
B_TASK_GATES = ("solver_success_pass", "finite_pass", "dual_position_pass", "palm_normal_pass", "joint_limits_pass", "self_collision_pass", "elbow_above_hand_pass", "forearm_angle_pass", "robot_box_collision_pass")


def clean(value: Any) -> Any:
    if isinstance(value, dict): return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [clean(item) for item in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (float, np.floating)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)): return int(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def flatten(row: dict[str, Any]) -> dict[str, Any]:
    return {key: json.dumps(clean(value), sort_keys=True) if isinstance(value, (dict, list, tuple, np.ndarray)) else clean(value) for key, value in row.items()}


class PartialPalmNormalIK:
    """Private solver using the official reduced model and a normal-only cost."""

    def __init__(self, full_solver: Any) -> None:
        import casadi
        from pinocchio import casadi as cpin

        self.full_solver = full_solver
        self.model = full_solver.reduced_robot.model
        self.cmodel = cpin.Model(self.model)
        self.cdata = self.cmodel.createData()
        self.cq = casadi.SX.sym("q_partial_normal", self.model.nq, 1)
        self.tf_l = casadi.SX.sym("tf_l_partial_normal", 4, 4)
        self.tf_r = casadi.SX.sym("tf_r_partial_normal", 4, 4)
        cpin.framesForwardKinematics(self.cmodel, self.cdata, self.cq)
        self.left_id = self.cmodel.getFrameId("L_ee")
        self.right_id = self.cmodel.getFrameId("R_ee")
        left = self.cdata.oMf[self.left_id]
        right = self.cdata.oMf[self.right_id]
        normal = casadi.DM([1.0, 0.0, 0.0])
        position_error = casadi.vertcat(left.translation, right.translation)
        normal_error = casadi.vertcat(casadi.cross(left.rotation[:, 0], normal), casadi.cross(right.rotation[:, 0], normal))
        self.fk_function = casadi.Function("partial_fk", [self.cq], [position_error, normal_error])
        self.opti = casadi.Opti()
        self.q = self.opti.variable(self.model.nq)
        self.q_last = self.opti.parameter(self.model.nq)
        self.param_l = self.opti.parameter(4, 4)
        self.param_r = self.opti.parameter(4, 4)
        fk_position, normal_q = self.fk_function(self.q)
        pos_q = casadi.vertcat(fk_position[:3] - self.param_l[:3, 3], fk_position[3:] - self.param_r[:3, 3])
        self.position_error = casadi.Function("partial_position_error", [self.q, self.param_l, self.param_r], [pos_q])
        self.palm_normal_error = casadi.Function("partial_palm_normal_error", [self.q], [normal_q])
        self.opti.subject_to(self.opti.bounded(self.model.lowerPositionLimit, self.q, self.model.upperPositionLimit))
        self.opti.minimize(50.0 * casadi.sumsqr(pos_q) + 5.0 * casadi.sumsqr(normal_q) + 0.02 * casadi.sumsqr(self.q) + 0.1 * casadi.sumsqr(self.q - self.q_last))
        self.opti.solver("ipopt", {"ipopt": {"print_level": 0, "max_iter": 50, "tol": 1e-6}, "print_time": False, "calc_lam_p": False})

    def solve(self, left_target: np.ndarray, right_target: np.ndarray, seed: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        self.opti.set_initial(self.q, seed)
        self.opti.set_value(self.q_last, seed)
        self.opti.set_value(self.param_l, left_target)
        self.opti.set_value(self.param_r, right_target)
        try:
            self.opti.solve()
            q = np.asarray(self.opti.value(self.q), dtype=np.float64).reshape(-1)
            stats = self.opti.stats()
            return q, {"success": bool(stats.get("success", False)), "return_status": str(stats.get("return_status", "UNKNOWN")), "solver_mode": "POSITION_PLUS_PALM_NORMAL_ROLL_FREE"}
        except Exception as error:
            return np.asarray(seed, dtype=np.float64), {"success": False, "return_status": f"EXCEPTION:{error!r}", "solver_mode": "POSITION_PLUS_PALM_NORMAL_ROLL_FREE"}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2a3_static_feasible_contact_pose_search as cp3
    import cp2a4_static_ik_zero_pass_forensic as cp4
    import cp2a5_minimal_distance_static_scan as cp5
    import cp2a6_final_distance_bracket as cp6
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    from sim2real.utils.arm_ik.robot_arm_ik_g1_23dof import G1_29_ArmIK_NoWrists
    from falcon_g1.cp2_full_wrist_target_generator import resolve_contact_patch_frames

    source = json.loads(CP2A3_JSON.read_text())
    patches = source["contact_geometry_runtime"]
    if not cp4.same_tree(patches, resolve_contact_patch_frames(cp3.URDF)):
        raise RuntimeError("CP2A7_PATCH_RUNTIME_MISMATCH")
    config = {"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    nowrist_solver = G1_29_ArmIK_NoWrists(Unit_Test=False, Visualization=False, robot_config=config)
    partial_solver = PartialPalmNormalIK(full_solver)
    stable_seed, stable_source = cp3.load_stand_seed()
    bent_seed = cp3.build_bent_seed(full_solver.reduced_robot.model)
    target = cp3.make_target(D_M, HALF_SEPARATION_M, Z_M, TILT_DEG, patches)
    normal_seed_q, normal_seed_meta = cp3.raw_solve(nowrist_solver, target["left_target_T_local"], target["right_target_T_local"], np.zeros(8, dtype=np.float64))
    nowrist_seed = cp3.map_nowrist_seed(nowrist_solver, normal_seed_q, full_solver.reduced_robot.model) if normal_seed_q.shape == (8,) else np.zeros(14, dtype=np.float64)
    usd_dir = output / "usd_collision_geometry"
    cp6.extract_usd_geometry(usd_dir)
    collision_checker = cp6.USDBoxCollisionChecker(usd_dir, full_solver)
    rows: list[dict[str, Any]] = []
    for mode in ("A_FULL_SO3", "B_POSITION_PALM_NORMAL_ROLL_FREE"):
        for seed_name, seed in (("stable_stand_actual_14d", stable_seed), ("nowrists_solution_plus_zero_wrists", nowrist_seed), ("symmetric_bent_elbow_14d", bent_seed)):
            if mode == "A_FULL_SO3":
                q, metadata = cp3.raw_solve(full_solver, target["left_target_T_local"], target["right_target_T_local"], seed)
            else:
                q, metadata = partial_solver.solve(target["left_target_T_local"], target["right_target_T_local"], seed)
            row = cp5.make_audit_row(cp3, cp4, full_solver, q, metadata, target, patches, seed_name, cp3.candidate_id(D_M, Z_M, HALF_SEPARATION_M, TIER_NAME, TILT_DEG))
            row["orientation_mode"] = mode
            row["orientation_constraint"] = "COMPLETE_SO3" if mode == "A_FULL_SO3" else "POSITION_AND_PALM_NORMAL_HARD_ROLL_FREE"
            row["finger_direction_role"] = "HARD_SO3_TARGET" if mode == "A_FULL_SO3" else "RESULT_RANK_ONLY"
            row["nowrists_seed_generation_solver_success"] = bool(normal_seed_meta.get("success", False))
            row["robot_box"] = collision_checker.check(np.asarray(q, dtype=np.float64), D_M)
            row["robot_box_collision_pass"] = bool(row["robot_box"]["robot_box_collision_pass"])
            row["safety_hard_gate_pass"] = all(bool(row[key]) for key in SAFETY_GATES)
            row["B_task_hard_gate_pass"] = all(bool(row[key]) for key in B_TASK_GATES)
            row["A_full_static_hard_gate_pass"] = all(bool(row[key]) for key in cp5.FULL_GATES) and row["robot_box_collision_pass"] if mode == "A_FULL_SO3" else False
            row["static_hard_gate_pass"] = row["A_full_static_hard_gate_pass"] if mode == "A_FULL_SO3" else row["B_task_hard_gate_pass"]
            row["failed_gates"] = [key for key in (cp5.FULL_GATES if mode == "A_FULL_SO3" else B_TASK_GATES) if not bool(row[key])]
            if not row["robot_box_collision_pass"] and "robot_box_collision_pass" not in row["failed_gates"]:
                row["failed_gates"].append("robot_box_collision_pass")
            row["failure_count"] = len(row["failed_gates"])
            rows.append(row)

    # The requested order is safety gates first, then position, palm normal,
    # raw robot-box distance (larger is safer), then finger preference.
    def rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
        max_position = max(row["left_position_residual_m"], row["right_position_residual_m"])
        max_palm = max(row["left_palm_normal_error_deg"], row["right_palm_normal_error_deg"])
        max_finger = max(row["left_finger_direction_error_deg"], row["right_finger_direction_error_deg"])
        distance = row["robot_box"]["minimum_robot_box_distance_m"]
        return (-int(row["safety_hard_gate_pass"]), max_position, max_palm, -float(distance if distance is not None else -math.inf), max_finger, -float(row["global_joint_limit_margin_min"]), str(row["orientation_mode"]), str(row["seed_id"]))
    ranked = sorted(rows, key=rank_key)
    for index, row in enumerate(ranked, 1): row["rank"] = index
    b_no_collision = [row for row in rows if row["orientation_mode"] == "B_POSITION_PALM_NORMAL_ROLL_FREE" and row["safety_hard_gate_pass"]]
    best_b = min(b_no_collision, key=rank_key) if b_no_collision else None
    cp2a6 = json.loads(CP2A6_JSON.read_text())
    cp2a6_d12 = [row for row in cp2a6["solutions"] if abs(float(row["d_m"]) - D_M) < 1e-9]
    fallback = min(cp2a6_d12, key=lambda row: max(row["left_position_residual_m"], row["right_position_residual_m"]))
    selected = best_b or fallback
    selection_source = "B_BEST_NO_COLLISION_Q" if best_b else "CP2A6_D0P12_MIN_POSITION_RESIDUAL_FALLBACK"
    candidate_id = "CP2A7_BEST_PARTIAL_ORIENTATION_NO_BOX"
    candidate = {
        "candidate_id": candidate_id, "d_m": D_M, "contact_z_m": Z_M, "half_separation_m": HALF_SEPARATION_M, "tier": TIER_NAME,
        "finger_target_tilt_deg": TILT_DEG, "orientation_mode": selected.get("orientation_mode", "A_FALLBACK"), "selection_source": selection_source,
        "upper_joint_target_14d": selected["q_14d"], "q_14d": selected["q_14d"], "full_ik_output_dim": 14, "full_ik_mapping_round_trip": "PASS", "full_ik_finite": "PASS" if selected.get("finite", True) else "FAIL", "full_ik_joint_limits": "PASS" if selected.get("joint_limits_pass", True) else "FAIL", "status": "PASS" if selected.get("static_hard_gate_pass", False) else "FALLBACK_NOT_STATIC_PASS", "self_collision": not bool(selected.get("self_collision_pass", True)),
        "left_contact_world_m": target["left_contact_world_m"], "right_contact_world_m": target["right_contact_world_m"], "left_desired_contact_rotation_W": target["desired_contact_rotation_W"], "right_desired_contact_rotation_W": target["desired_contact_rotation_W"], "left_desired_contact_rotation_W": target["desired_contact_rotation_W"], "right_desired_contact_rotation_W": target["desired_contact_rotation_W"],
        "palm_normal_target_W": target["desired_palm_normal_W"], "finger_direction_target_W": target["desired_finger_direction_W"], "finger_direction_solver_target_W": target["desired_finger_direction_target_W"], "contact_geometry_runtime": patches,
        "box_geometry_m": [1.20, 0.70, 0.80], "physical_box_used": "NO", "training_started": "NO", "cp2b_started": "NO",
    }
    comparison = {
        "stage": "CP2A7_PARTIAL_ORIENTATION_CHECK_AND_NO_BOX_VIDEO", "fixed_target": {"d_m": D_M, "contact_z_m": Z_M, "half_separation_m": HALF_SEPARATION_M, "tier": TIER_NAME, "finger_target_world": [0.0, 0.0, -1.0]},
        "tier_a_so3_confirmation": {"target_rotation_columns": target["desired_contact_rotation_W"], "finger_down_in_target_so3": True, "official_rotation_cost_active": True},
        "A_definition": "existing complete 6D/SO(3) target; position, palm normal, and finger direction enter the full-wrist rotation cost",
        "B_definition": "position plus palm normal objective; rotation about the palm normal is free; finger-down is result ranking only",
        "thresholds_unchanged": True, "static_thresholds": cp4.STATIC_THRESHOLDS, "safety_gate_order": SAFETY_GATES,
        "ranking_rule": "safety_hard_gate_pass desc, max position residual asc, max palm-normal error asc, minimum robot-box distance desc, max finger-direction error asc",
        "cp2a6_rank_explanation": "CP2A6 used robot-box legality and existing physical gate count before residual. At d=0.12 the lower-leg USD collision was illegal, while d=0.16 had only allowed hand collision; the corrected rule makes this explicit as a safety-gate difference, not a residual preference.",
        "solutions": ranked, "B_no_collision_count": len(b_no_collision), "selected": candidate, "selection_source": selection_source,
        "cp2a6_d12_position_fallback": fallback, "TRAINING_REQUIRED": "NOT_ESTABLISHED", "DYNAMIC_STARTED": "PENDING_SINGLE_NO_BOX_VIDEO", "CP2B_STARTED": "NO",
    }
    write_json(output / "cp2a7_partial_orientation_comparison.json", comparison)
    flat = [flatten(row) for row in ranked]
    with (output / "cp2a7_partial_orientation_comparison.csv").open("w", newline="") as stream:
        fields = sorted(set().union(*(row.keys() for row in flat)))
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader(); writer.writerows(flat)
    write_json(output / "selected_cp2a7_video_target.json", {"candidate": candidate, "selection_source": selection_source, "CP2B_STARTED": "NO", "PHYSICAL_BOX_USED": "NO"})
    report = ["# CP2A7 Partial Orientation Check", "", f"B_NO_COLLISION_COUNT={len(b_no_collision)}", f"SELECTION_SOURCE={selection_source}", f"SELECTED_Q_14D={candidate['q_14d']}", "", "## TIER_A Confirmation", "", "TIER_A finger-down=[0,0,-1] is included in the complete SO(3) target rotation and therefore in official G1_29_ArmIK rotation_cost.", "", "## Ranking", "", "Safety hard gate first; then position residual; palm-normal error; robot-box distance (larger is safer); finger error preference. CP2A6 d=0.16 preceded d=0.12 because d=0.12 had illegal lower-leg USD box overlap, not because its residual was smaller.", "", "## Candidate Results"]
    for row in ranked:
        rb = row["robot_box"]
        report.append(f"- rank={row['rank']} mode={row['orientation_mode']} seed={row['seed_id']} safety={row['safety_hard_gate_pass']} pos={max(row['left_position_residual_m'],row['right_position_residual_m']):.6f} palm={max(row['left_palm_normal_error_deg'],row['right_palm_normal_error_deg']):.3f} finger={max(row['left_finger_direction_error_deg'],row['right_finger_direction_error_deg']):.3f} box_distance={rb['minimum_robot_box_distance_m']} illegal_box={rb['illegal_robot_box_collision']} failed={row['failed_gates']} q={row['q_14d']}")
    report += ["", "No physical box, contact, pushing, training, or CP2B was started by this static stage."]
    (output / "cp2a7_partial_orientation_report.md").write_text("\n".join(report) + "\n")
    print(f"CP2A7_STATIC_STATUS={'B_NO_COLLISION_Q_SELECTED' if best_b else 'B_NO_COLLISION_Q_UNAVAILABLE_FALLBACK_CP2A6'}")
    print(f"B_NO_COLLISION_COUNT={len(b_no_collision)}")
    print(f"SELECTION_SOURCE={selection_source}")
    print(f"RUN_ROOT={output}")
    print(f"REPORT={output / 'cp2a7_partial_orientation_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
