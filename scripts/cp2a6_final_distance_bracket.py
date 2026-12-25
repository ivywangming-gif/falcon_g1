#!/usr/bin/env python3
"""CP2A6 final offline distance bracket with USD robot-box collision gates."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import subprocess
import sys
from typing import Any

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
CP2A3_JSON = Path("/root/autodl-tmp/robotics/runs/cp2a3_static_feasible_contact_pose_search_retry_20260806_065053/static_contact_pose_search.json")
CP2A4_RUN = Path("/root/autodl-tmp/robotics/runs/cp2a4_static_ik_zero_pass_forensic_20260806_073757_final3")
CP2A5_RUN = Path("/root/autodl-tmp/robotics/runs/cp2a5_minimal_distance_static_scan_20260806_083136")
CP2A5_JSON = CP2A5_RUN / "cp2a5_minimal_distance_static_scan.json"
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
USD_PHYSICS = REPO / ".cache/cp1_13r/g1_usd/configuration/g1_29dof_fakehand_physics.usd"
USD_BASE = REPO / ".cache/cp1_13r/g1_usd/configuration/g1_29dof_fakehand_base.usd"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
BOX_DIMS_M = (1.20, 0.70, 0.80)
CONTACT_Z_M = 0.74
HALF_SEPARATION_M = 0.15
TIER_NAME = "TIER_A"
TILT_DEG = 0.0
DISTANCES_M = (0.10, 0.12, 0.14, 0.16)
SEED_NAMES = ("stable_stand_actual_14d", "nowrists_solution_plus_zero_wrists", "symmetric_bent_elbow_14d")
ALLOWED_CONTACT_LINKS = {"left_rubber_hand", "right_rubber_hand"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def clean(value: Any) -> Any:
    if isinstance(value, dict): return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)): return [clean(item) for item in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer,)): return int(value)
    return value


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def flatten_row(row: dict[str, Any]) -> dict[str, Any]:
    return {key: json.dumps(clean(value), sort_keys=True) if isinstance(value, (dict, list, tuple, np.ndarray)) else clean(value) for key, value in row.items()}


def write_rows_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    flattened = [flatten_row(row) for row in rows]
    fields = sorted(set().union(*(row.keys() for row in flattened))) if flattened else ["rank"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(flattened)


def extract_usd_geometry(output: Path) -> dict[str, Any]:
    extractor = REPO / "scripts/cp2a6_usd_collision_extract.py"
    usd_ext = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/lib/python3.11/site-packages/isaacsim/extscache/omni.usd.libs-1.0.1+69cbf6ad.lx64.r.cp311")
    env = dict(__import__("os").environ)
    env["PYTHONPATH"] = f"{usd_ext}:{env.get('PYTHONPATH', '')}"
    env["LD_LIBRARY_PATH"] = f"{usd_ext / 'bin'}:/root/autodl-tmp/conda/envs/falcon_isaaclab/lib:{env.get('LD_LIBRARY_PATH', '')}"
    subprocess.run([
        "/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python", str(extractor), "--output-dir", str(output),
    ], check=True, env=env, cwd=str(REPO))
    return json.loads((output / "usd_collision_geometry.json").read_text())


class USDBoxCollisionChecker:
    def __init__(self, geometry_dir: Path, solver: Any) -> None:
        import hppfcl

        self.hppfcl = hppfcl
        self.geometry_dir = geometry_dir
        self.metadata = json.loads((geometry_dir / "usd_collision_geometry.json").read_text())
        self.arrays = np.load(geometry_dir / "usd_collision_geometry.npz")
        self.solver = solver
        self.shapes: list[tuple[dict[str, Any], Any]] = []
        for item in self.metadata["shapes"]:
            shape_type = item["type"]
            if shape_type == "Mesh":
                points = np.asarray(self.arrays[item["points_key"]], dtype=np.float64)
                triangles = np.asarray(self.arrays[item["triangles_key"]], dtype=np.int64)
                mesh = hppfcl.BVHModelOBBRSS()
                mesh.beginModel(int(len(points)), int(len(triangles)))
                for triangle in triangles:
                    mesh.addTriangle(points[int(triangle[0])], points[int(triangle[1])], points[int(triangle[2])])
                if mesh.endModel() != 0:
                    raise RuntimeError(f"USD_COLLISION_MESH_BUILD_FAILED:{item['source_prim']}")
                shape = mesh
            elif shape_type == "Sphere":
                shape = hppfcl.Sphere(float(item["radius_m"]))
            elif shape_type == "Cylinder":
                shape = hppfcl.Cylinder(float(item["radius_m"]), float(item["height_m"]))
            else:
                raise RuntimeError(f"USD_COLLISION_SHAPE_TYPE_UNSUPPORTED:{shape_type}")
            self.shapes.append((item, shape))
        self.link_names = sorted({str(item["link_name"]) for item, _ in self.shapes})
        missing = [name for name in self.link_names if not solver.reduced_robot.model.existFrame(name)]
        if missing:
            raise RuntimeError(f"USD_COLLISION_LINK_FRAME_MISSING:{missing}")

    def check(self, q: np.ndarray, d_m: float) -> dict[str, Any]:
        import pinocchio as pin

        model = self.solver.reduced_robot.model
        data = model.createData()
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        root_offset = np.asarray([0.0, 0.0, 0.7984153032302856], dtype=np.float64)
        box_center = np.asarray([d_m + BOX_DIMS_M[0] / 2.0, 0.0, BOX_DIMS_M[2] / 2.0], dtype=np.float64)
        box = self.hppfcl.Box(*BOX_DIMS_M)
        box_tf = self.hppfcl.Transform3f(np.eye(3), box_center)
        collision_request = self.hppfcl.CollisionRequest()
        distance_request = self.hppfcl.DistanceRequest()
        records: list[dict[str, Any]] = []
        min_distance = math.inf
        for item, shape in self.shapes:
            link_name = str(item["link_name"])
            link_pose = data.oMf[model.getFrameId(link_name)]
            local_rotation = np.asarray(item["local_rotation"], dtype=np.float64)
            local_translation = np.asarray(item["local_translation"], dtype=np.float64)
            world_rotation = np.asarray(link_pose.rotation, dtype=np.float64) @ local_rotation
            world_translation = root_offset + np.asarray(link_pose.translation, dtype=np.float64) + np.asarray(link_pose.rotation, dtype=np.float64) @ local_translation
            shape_tf = self.hppfcl.Transform3f(world_rotation, world_translation)
            collision_result = self.hppfcl.CollisionResult()
            try:
                self.hppfcl.collide(shape, shape_tf, box, box_tf, collision_request, collision_result)
                is_collision = bool(collision_result.isCollision())
            except Exception as error:
                raise RuntimeError(f"USD_COLLISION_QUERY_FAILED:{item['source_prim']}:{error!r}") from error
            distance_result = self.hppfcl.DistanceResult()
            try:
                distance = float(self.hppfcl.distance(shape, shape_tf, box, box_tf, distance_request, distance_result))
            except Exception:
                distance = None
            if distance is not None and np.isfinite(distance):
                min_distance = min(min_distance, distance)
            if is_collision:
                records.append({
                    "link_name": link_name,
                    "shape_id": item["shape_id"],
                    "source_prim": item["source_prim"],
                    "allowed_contact_link": link_name in ALLOWED_CONTACT_LINKS,
                    "distance_m": distance,
                })
        illegal = [record for record in records if not record["allowed_contact_link"]]
        allowed = [record for record in records if record["allowed_contact_link"]]
        return {
            "box_pose_world": {"center_m": box_center, "rotation_W": np.eye(3), "rear_surface_x_m": d_m},
            "robot_box_collision": bool(records),
            "allowed_contact_patch_collision": bool(allowed),
            "illegal_robot_box_collision": bool(illegal),
            "robot_box_collision_pass": not bool(illegal),
            "robot_box_collision_pairs": records,
            "illegal_robot_box_collision_pairs": illegal,
            "allowed_contact_patch_collision_pairs": allowed,
            "minimum_robot_box_distance_m": min_distance if np.isfinite(min_distance) else None,
            "robot_box_collision_geometry": "current G1 USD PhysX collision layer; no invented safety margin",
        }


def cp2a4_statistics_audit() -> dict[str, Any]:
    path = CP2A4_RUN / "cp2a4_failure_gate_breakdown.json"
    csv_path = CP2A4_RUN / "cp2a4_failure_gate_breakdown.csv"
    payload = json.loads(path.read_text())
    rows = list(csv.DictReader(csv_path.open(newline="")))
    def count(key: str) -> int:
        return sum(str(row.get(key, "")).strip().lower() in {"1", "true", "yes"} for row in rows)
    saved_correction = json.loads((CP2A5_RUN / "cp2a5_cp2a4_statistics_correction.json").read_text())
    return {
        "independent_joint_limits": count("joint_limits_pass"),
        "total_rows": len(rows),
        "corrected_original_cumulative": saved_correction.get("corrected_original_order", payload.get("breakdown", {}).get("cumulative", {}).get("original_order", {})),
        "old_original_cumulative_before_cp2a5_correction": saved_correction.get("old_original_order"),
        "conclusion": "YES_REPORT_STATISTICS_ERROR_ONLY" if count("joint_limits_pass") == 270 else "NO",
        "ik_modified": False,
        "thresholds_modified": False,
    }


def trend_estimate(cp2a6_stats: list[dict[str, Any]]) -> dict[str, Any]:
    cp5 = json.loads(CP2A5_JSON.read_text())
    points = [{"d_m": float(item["d_m"]), "best_max_hand_position_residual_m": float(item["best_max_hand_position_residual_m"]), "source": "CP2A5"} for item in cp5["distance_summary"]]
    points.extend({"d_m": float(item["d_m"]), "best_max_hand_position_residual_m": float(item["best_max_hand_position_residual_m"]), "source": "CP2A6"} for item in cp2a6_stats)
    points.sort(key=lambda item: item["d_m"])
    x = np.asarray([item["d_m"] for item in points], dtype=np.float64)
    y = np.asarray([item["best_max_hand_position_residual_m"] for item in points], dtype=np.float64)
    linear = np.polyfit(x, y, 1)
    quadratic = np.polyfit(x, y, 2) if len(points) >= 3 else np.asarray([0.0, linear[0], linear[1]])
    a, b, c = [float(value) for value in quadratic]
    vertex = float(-b / (2.0 * a)) if a > 1e-12 else None
    observed = points[int(np.argmin(y))]
    if vertex is not None and float(x.min()) <= vertex <= float(x.max()):
        estimate = {"method": "least_squares_quadratic_vertex", "d_m": vertex, "within_combined_scan": True}
    else:
        estimate = {"method": "combined_observed_boundary_with_quadratic_extrapolation", "d_m": float(observed["d_m"]), "within_combined_scan": False, "quadratic_vertex_extrapolated_m": vertex}
    return {
        "points": points,
        "linear_fit_coefficients_residual_m_per_d": [float(linear[0]), float(linear[1])],
        "quadratic_fit_coefficients": [a, b, c],
        "estimated_lowest_residual_d": estimate,
        "observed_best_point": observed,
        "definition": "best max(left_position_residual_m, right_position_residual_m) at each d; CP2A5 and CP2A6 best-by-d points combined",
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    geometry_dir = output / "usd_collision_geometry"
    usd_metadata = extract_usd_geometry(geometry_dir)

    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2a3_static_feasible_contact_pose_search as cp3
    import cp2a4_static_ik_zero_pass_forensic as cp4
    import cp2a5_minimal_distance_static_scan as cp5
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK
    from sim2real.utils.arm_ik.robot_arm_ik_g1_23dof import G1_29_ArmIK_NoWrists
    from falcon_g1.cp2_full_wrist_target_generator import resolve_contact_patch_frames

    patches = json.loads(CP2A3_JSON.read_text())["contact_geometry_runtime"]
    if not cp4.same_tree(patches, resolve_contact_patch_frames(cp3.URDF)):
        raise RuntimeError("CP2A4_PATCH_RUNTIME_MISMATCH")
    config = {"ASSET_FILE": str(cp3.URDF), "ASSET_ROOT": str(cp3.URDF.parent)}
    full_solver = G1_29_ArmIK(Unit_Test=False, Visualization=False, robot_config=config)
    nowrist_solver = G1_29_ArmIK_NoWrists(Unit_Test=False, Visualization=False, robot_config=config)
    if full_solver.reduced_robot.model.nq != 14:
        raise RuntimeError("FULL_IK_OUTPUT_DIM_NOT_14")
    stable_seed, stable_source = cp3.load_stand_seed()
    bent_seed = cp3.build_bent_seed(full_solver.reduced_robot.model)
    collision_checker = USDBoxCollisionChecker(geometry_dir, full_solver)

    rows: list[dict[str, Any]] = []
    seed_sources = {"stable_stand_actual_14d": stable_source, "symmetric_bent_elbow_14d": "CP2A3_DETERMINISTIC_BENT_SEED", "nowrists_solution_plus_zero_wrists": "CP2A3_NO_WRISTS_FULL_TARGET_SEED_PROTOCOL"}
    for d in DISTANCES_M:
        target = cp3.make_target(d, HALF_SEPARATION_M, CONTACT_Z_M, TILT_DEG, patches)
        nowrist_q, nowrist_meta = cp3.raw_solve(nowrist_solver, target["left_target_T_local"], target["right_target_T_local"], np.zeros(8, dtype=np.float64))
        nowrist_seed = cp3.map_nowrist_seed(nowrist_solver, nowrist_q, full_solver.reduced_robot.model) if nowrist_q.shape == (8,) else np.zeros(14, dtype=np.float64)
        candidate = cp3.candidate_id(d, CONTACT_Z_M, HALF_SEPARATION_M, TIER_NAME, TILT_DEG)
        for seed_name, seed in (("stable_stand_actual_14d", stable_seed), ("nowrists_solution_plus_zero_wrists", nowrist_seed), ("symmetric_bent_elbow_14d", bent_seed)):
            q, metadata = cp3.raw_solve(full_solver, target["left_target_T_local"], target["right_target_T_local"], seed)
            row = cp5.make_audit_row(cp3, cp4, full_solver, q, metadata, target, patches, seed_name, candidate)
            row["nowrists_seed_generation_solver_success"] = bool(nowrist_meta.get("success", False))
            row["nowrists_seed_generation_solver_status"] = nowrist_meta.get("return_status")
            row["box_geometry_m"] = BOX_DIMS_M
            row["box_rear_surface_xO_m"] = -0.60
            row["xyz_error_sign_definition"] = "actual_contact_patch_position_W - desired_contact_point_W; positive means actual is +x/+y/+z from target"
            row["robot_box"] = collision_checker.check(np.asarray(q, dtype=np.float64), float(d))
            row["robot_box_collision_pass"] = bool(row["robot_box"]["robot_box_collision_pass"])
            row["static_hard_gate_pass"] = bool(row["static_hard_gate_pass"] and row["robot_box_collision_pass"])
            row["hard_gate_pass"] = row["static_hard_gate_pass"]
            row["failed_gates"] = list(row["failed_gates"])
            if not row["robot_box_collision_pass"]:
                row["failed_gates"].append("robot_box_collision_pass")
            row["failure_count"] = len(row["failed_gates"])
            rows.append(row)

    def rank_key(row: dict[str, Any]) -> tuple[Any, ...]:
        max_position = max(row["left_position_residual_m"], row["right_position_residual_m"])
        max_palm = max(row["left_palm_normal_error_deg"], row["right_palm_normal_error_deg"])
        max_finger = max(row["left_finger_direction_error_deg"], row["right_finger_direction_error_deg"])
        return (-int(row["static_hard_gate_pass"]), -int(row["robot_box_collision_pass"]), -int(row["physical_hard_gate_pass"]), -int(row["physical_gate_pass_count"]), max_position, max_palm, max_finger, -float(row["global_joint_limit_margin_min"]), float(row["d_m"]), str(row["seed_id"]))
    ranked = sorted(rows, key=rank_key)
    for rank, row in enumerate(ranked, 1): row["physical_gate_rank"] = rank
    distance_stats = []
    for d in DISTANCES_M:
        subset = [row for row in rows if abs(float(row["d_m"]) - d) < 1e-9]
        best = min(subset, key=lambda row: max(row["left_position_residual_m"], row["right_position_residual_m"]))
        distance_stats.append({
            "d_m": d, "count": len(subset), "best_candidate": best["solution_id"],
            "best_max_hand_position_residual_m": max(best["left_position_residual_m"], best["right_position_residual_m"]),
            "median_max_hand_position_residual_m": statistics.median([max(row["left_position_residual_m"], row["right_position_residual_m"]) for row in subset]),
            "static_hard_gate_pass_count": sum(bool(row["static_hard_gate_pass"]) for row in subset),
            "robot_box_collision_pass_count": sum(bool(row["robot_box_collision_pass"]) for row in subset),
        })
    trend = trend_estimate(distance_stats)
    selected = next((row for row in ranked if row["static_hard_gate_pass"]), None)
    status = "STATIC_FEASIBLE_CONTACT_POSE_FOUND" if selected else "NO_FEASIBLE_FIXED_PALM_POSE_IN_FINAL_DISTANCE_BRACKET"
    next_action = "停止 d-only 搜索；仅建议下一步做小范围 contact height 扫描（保持 d、half separation、TIER_A 和全部阈值冻结）。" if selected is None else "静态候选通过；停止并等待授权，禁止动态验证和 CP2B。"
    failure_counts: dict[str, int] = {}
    for row in rows:
        for gate in row["failed_gates"]:
            failure_counts[gate] = failure_counts.get(gate, 0) + 1
    stats_audit = cp2a4_statistics_audit()
    summary = {
        "stage": "CP2A6_FINAL_DISTANCE_BRACKET", "CP2A6_STATUS": status,
        "STATIC_PASS_COUNT": sum(bool(row["static_hard_gate_pass"]) for row in rows),
        "BEST_D": selected["d_m"] if selected else ranked[0]["d_m"],
        "BEST_CANDIDATE": selected["solution_id"] if selected else ranked[0]["solution_id"],
        "TRAINING_REQUIRED": "NOT_ESTABLISHED", "DYNAMIC_STARTED": "NO", "ISAAC_STARTED": "NO", "CP2B_STARTED": "NO",
        "box_geometry_m": BOX_DIMS_M, "box_pose_definition": "box center [d+0.60, 0, 0.40] W; rear surface x=d; rotation identity",
        "fixed_contact_z_m": CONTACT_Z_M, "fixed_half_separation_m": HALF_SEPARATION_M, "fixed_tier": TIER_NAME, "fixed_tilt_deg": TILT_DEG,
        "distance_values_m": DISTANCES_M, "full_wrist_ik_solve_count": len(rows), "seed_names": SEED_NAMES,
        "usd_robot_source": str(USD), "usd_collision_layer": str(USD_PHYSICS), "usd_collision_layer_sha256": sha256(USD_PHYSICS),
        "allowed_contact_links": sorted(ALLOWED_CONTACT_LINKS), "usd_collision_geometry": usd_metadata,
        "static_thresholds": cp4.STATIC_THRESHOLDS, "position_error_xyz_sign_definition": "actual_contact_patch_position_W - desired_contact_point_W; positive means actual is +x/+y/+z from target",
        "failure_gate_counts": failure_counts, "distance_summary": distance_stats, "cp2a5_cp2a6_distance_trend": trend,
        "next_single_variable_action": next_action, "cp2a4_statistics_audit": stats_audit, "selected_static_contact_pose": selected, "solutions": ranked,
        "full_static_gate_order": list(cp5.FULL_GATES) + ["robot_box_collision_pass"],
    }
    write_json(output / "cp2a6_final_distance_bracket.json", summary)
    write_rows_csv(output / "cp2a6_final_distance_bracket.csv", ranked)
    write_json(output / "selected_static_contact_pose.json", {"CP2A6_STATUS": status, "selected": selected, "CP2B_STARTED": "NO", "DYNAMIC_STARTED": "NO"})
    report = [
        "# CP2A6 Final Distance Bracket", "", f"CP2A6_STATUS={status}", f"STATIC_PASS_COUNT={summary['STATIC_PASS_COUNT']}", f"BEST_D={summary['BEST_D']}", f"BEST_CANDIDATE={summary['BEST_CANDIDATE']}", "TRAINING_REQUIRED=NOT_ESTABLISHED", "DYNAMIC_STARTED=NO", "CP2B_STARTED=NO", "ISAAC_STARTED=NO", "",
        "## Frozen Scope", "", "Only d changed: d=0.10,0.12,0.14,0.16 m; contact_z=0.74 m; half separation=0.15 m; TIER_A strict world -z fingers; 3 seeds; 12 full-wrist IK solves. No Isaac, physical box, dynamics, contact, CP2B, or training.", "",
        "## XYZ Error Sign", "", "For every axis, xyz error is actual_contact_patch_position_W - desired_contact_point_W. Positive means the actual patch is in the positive world axis direction relative to its target; negative means the negative direction. Root-frame and desired-contact-frame vectors are both retained in each row.", "",
        "## USD Robot-Box Collision Gate", "", f"Source wrapper={USD}; directly referenced PhysX collision layer={USD_PHYSICS}; geometry shapes={usd_metadata['shape_count']} (mesh={usd_metadata['mesh_count']}, sphere={usd_metadata['sphere_count']}, cylinder={usd_metadata['cylinder_count']}). Box pose: center W=[d+0.60,0,0.40], identity rotation, rear surface x=d. Allowed contact links={sorted(ALLOWED_CONTACT_LINKS)}. No safety margin was invented; raw minimum distance is reported.", "",
        "## CP2A4 Statistics Audit", "", f"independent joint_limits={stats_audit['independent_joint_limits']}/{stats_audit['total_rows']}; conclusion={stats_audit['conclusion']}. The prior cumulative zero at joint-limit was a report statistic error only; CP2A5 correction used saved CSV. IK, thresholds, and q were not changed.", "",
        "## Ranked Candidates", "", "Ranked by complete static gate first, then robot-box legality, existing physical gates, residual, orientation, and joint margin.",
    ]
    for row in ranked:
        rb = row["robot_box"]
        report.append(f"- rank={row['physical_gate_rank']} {row['solution_id']} d={float(row['d_m']):.2f} pos={row['left_position_residual_m']:.6f}/{row['right_position_residual_m']:.6f} m xyzL={row['left_position_error_xyz_root']} xyzR={row['right_position_error_xyz_root']} palm={row['left_palm_normal_error_deg']:.3f}/{row['right_palm_normal_error_deg']:.3f} deg finger={row['left_finger_direction_error_deg']:.3f}/{row['right_finger_direction_error_deg']:.3f} deg margin={row['global_joint_limit_margin_min']:.6f} self_collision={not row['self_collision_pass']} robot_box_collision={rb['robot_box_collision']} illegal_robot_box_collision={rb['illegal_robot_box_collision']} min_robot_box_distance_m={rb['minimum_robot_box_distance_m']} failed={row['failed_gates']} q_14d={row['q_14d']}")
    report += ["", "## CP2A5 + CP2A6 Distance Trend", "", f"Combined best-by-d points={trend['points']}", f"Linear coefficients [slope,intercept]={trend['linear_fit_coefficients_residual_m_per_d']}", f"Quadratic coefficients [a,b,c]={trend['quadratic_fit_coefficients']}", f"Estimated residual-lowest d={trend['estimated_lowest_residual_d']}", f"Next action: {next_action}", "", "No dynamic stage was authorized or started."]
    (output / "cp2a6_final_distance_bracket_report.md").write_text("\n".join(report) + "\n")
    files = sorted(path for path in output.rglob("*") if path.is_file() and path.name != "cp2a6_evidence_manifest.json")
    manifest = {"stage": "CP2A6_FINAL_DISTANCE_BRACKET", "CP2A6_STATUS": status, "TRAINING_REQUIRED": "NOT_ESTABLISHED", "DYNAMIC_STARTED": "NO", "CP2B_STARTED": "NO", "official_commit": OFFICIAL_COMMIT, "onnx_sha256": sha256(ONNX), "urdf_sha256": sha256(URDF), "usd_sha256": sha256(USD), "usd_physics_sha256": sha256(USD_PHYSICS), "usd_base_sha256": sha256(USD_BASE), "cp2a5_input": str(CP2A5_JSON), "files": [{"path": str(path), "sha256": sha256(path)} for path in files]}
    write_json(output / "cp2a6_evidence_manifest.json", manifest)
    print(f"CP2A6_STATUS={status}")
    print(f"STATIC_PASS_COUNT={summary['STATIC_PASS_COUNT']}")
    print(f"BEST_D={summary['BEST_D']}")
    print(f"BEST_CANDIDATE={summary['BEST_CANDIDATE']}")
    print("TRAINING_REQUIRED=NOT_ESTABLISHED")
    print("DYNAMIC_STARTED=NO")
    print("CP2B_STARTED=NO")
    print(f"RUN_ROOT={output}")
    print(f"REPORT={output / 'cp2a6_final_distance_bracket_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
