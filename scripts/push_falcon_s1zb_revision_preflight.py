#!/usr/bin/env python3
"""S1ZB revision: offline H_SAFE/F_SAFE selection and reference contract.

This program only reads saved S1ZA/S1V evidence and source trajectories.  It
does not import Isaac, start PPO, solve IK, or modify the physical PALMAR_FACE
definition.  In particular, target contact height is derived from the S1T
physical palm support point, never from the wrist-link origin.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
for _path in (REPO / "src", REPO / "scripts"):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
from push_falcon_s1za_audit import parse_obj_vertices, trajectory_geometry


TARGET_VX_MPS = 0.3
TARGET_BOX = {"dimensions_m": [1.40, 0.70, 0.80], "mass_kg": 5.0, "ground_friction": 0.15}
ENGINEERING_STANDOFF_ADJUSTMENT_M = 0.03
PRIMARY_SUPPORT_HEIGHT_MAX_M = 0.75
PRIMARY_SUPPORT_HEIGHT_MIN_M = 0.0
OFFICIAL_ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
EXPECTED_ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--s1za-root", type=Path, required=True)
    parser.add_argument("--s1v-envelope", type=Path, required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    return parser.parse_args()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def number(row: dict, name: str) -> float:
    value = float(row[name])
    if not math.isfinite(value):
        raise ValueError(f"NONFINITE_CSV:{name}")
    return value


def flag(row: dict, name: str) -> bool:
    return str(row[name]).strip().lower() in {"1", "true", "yes"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def source_summary(row: dict) -> dict:
    fields = (
        "trajectory_id", "source_npz", "status", "active_segment_start_frame",
        "active_segment_end_frame", "active_segment_duration_s",
        "active_speed_threshold_mps", "bilateral_contact_ratio_active",
        "high_edge_like", "high_edge_like_frame_ratio", "object_forward_speed_mps",
        "object_vy_B_mps", "object_wz_B_radps", "pelvis_standoff_m",
        "left_wrist_height_normalized", "right_wrist_height_normalized",
        "left_top_edge_distance_normalized", "right_top_edge_distance_normalized",
        "hand_separation_m", "hand_separation_normalized",
        "torso_relative_pelvis_pitch_deg", "left_elbow_angle_deg", "right_elbow_angle_deg",
    )
    return {field: row.get(field) for field in fields}


def safe_interval(source_standoff: float, d_min: float) -> dict:
    engineering = [source_standoff - ENGINEERING_STANDOFF_ADJUSTMENT_M,
                   source_standoff + ENGINEERING_STANDOFF_ADJUSTMENT_M]
    hard_lower = max(d_min, engineering[0])
    hard_upper = engineering[1]
    return {
        "source_value_m": source_standoff,
        "safety_lower_bound_m": d_min,
        "existing_engineering_adjustment_m": ENGINEERING_STANDOFF_ADJUSTMENT_M,
        "existing_engineering_interval_m": engineering,
        "reach_contact_bounds": {
            "lower_m": None,
            "upper_m": None,
            "treatment": "No separately validated numeric reach/contact bound is present in S1ZA/S1V; no unverified bound was invented for this offline preflight.",
        },
        "feasible_interval_m": [hard_lower, hard_upper],
        "resolved_default_m": source_standoff if hard_lower <= source_standoff <= hard_upper else None,
        "feasible": bool(hard_lower <= hard_upper),
        "empty_intersection_constraints": ([] if hard_lower <= hard_upper else [
            "dynamic_leg_safe_standoff_lower_bound", "existing_plus_minus_0p03_engineering_interval"
        ]),
    }


def quantile_summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    if values.size == 0 or not np.all(np.isfinite(values)):
        raise ValueError("NONFINITE_OR_EMPTY_GEOMETRY_SERIES")
    return {name: float(np.quantile(values, q)) for name, q in (("p10", .10), ("p25", .25), ("median", .50), ("p75", .75), ("p90", .90))}


def source_physical_support(row: dict, body_mapping: dict, asset_vertices: np.ndarray) -> dict:
    """Recompute S1T PALMAR_FACE support coordinates over the saved active segment."""
    source = Path(row["source_npz"])
    required = {"fps", "body_pos_w", "body_quat_w", "object_pos_w", "object_quat_w", "contact_info", "object_mesh_scale"}
    with np.load(source, allow_pickle=False) as archive:
        missing = sorted(required - set(archive.files))
        if missing:
            raise ValueError("RETARGET_PIPELINE_MISSING_NPZ_KEYS:" + ",".join(missing))
        data = {name: archive[name] for name in archive.files}
    geometry = trajectory_geometry(data, body_mapping, asset_vertices)
    if geometry["status"] != "ACTIVE_PUSH" or geometry["active_segment"].size == 0:
        raise ValueError("RETARGET_PIPELINE_ACTIVE_PUSH_PARSE_FAILED:" + geometry["status"])
    expected_start, expected_end = int(row["active_segment_start_frame"]), int(row["active_segment_end_frame"])
    segment = np.asarray(geometry["active_segment"], dtype=np.int64)
    if int(segment[0]) != expected_start or int(segment[-1]) != expected_end:
        raise ValueError("ACTIVE_PUSH_SEGMENT_DISAGREES_WITH_S1ZA_ARTIFACT")
    _raw, physical, provenance = physical_palmar_frame_payload()
    rotation = np.asarray(geometry["object_rotations"], dtype=np.float64)
    object_position = np.asarray(geometry["object_positions"], dtype=np.float64)
    basis = np.asarray(geometry["basis"], dtype=np.float64)
    lower = np.asarray(geometry["box_bounds_push_lateral_up"]["lower"], dtype=np.float64)
    upper = np.asarray(geometry["box_bounds_push_lateral_up"]["upper"], dtype=np.float64)
    extent = upper - lower
    result = {"frame_provenance": provenance, "source_box_bounds_push_lateral_up_m": {"lower": lower, "upper": upper}}
    for side in ("left", "right"):
        index = int(body_mapping["link_to_body_index"][f"{side}_rubber_hand"])
        hand_position = np.asarray(data["body_pos_w"], dtype=np.float64)[:, index]
        from push_falcon_s1za_audit import quat_to_matrix
        hand_rotation = quat_to_matrix(np.asarray(data["body_quat_w"], dtype=np.float64)[:, index])
        support_world = hand_position + np.einsum("tij,j->ti", hand_rotation, physical[side]["offset"])
        normal_world = np.einsum("tij,j->ti", hand_rotation, physical[side]["normal_local"])
        support_raw = np.einsum("tji,tj->ti", rotation, support_world - object_position)
        support_plu = np.einsum("ti,ij->tj", support_raw, basis)
        normal_raw = np.einsum("tji,tj->ti", rotation, normal_world)
        normal_push = np.einsum("ti,i->t", normal_raw, np.asarray(geometry["direction_local"], dtype=np.float64))
        wrist_support_delta = support_world[:, 2] - hand_position[:, 2]
        normal_coordinate = support_plu[:, 0] - lower[0]
        lateral_normalized = (support_plu[:, 1] - lower[1]) / max(extent[1], 1.e-12)
        height_normalized = (support_plu[:, 2] - lower[2]) / max(extent[2], 1.e-12)
        selected = segment
        result[side] = {
            "rubber_hand_body_index": index,
            "physical_support_not_wrist": {
                "support_height_world_m": quantile_summary(support_world[selected, 2]),
                "wrist_link_origin_height_world_m": quantile_summary(hand_position[selected, 2]),
                "support_minus_wrist_z_m": quantile_summary(wrist_support_delta[selected]),
            },
            "source_relative_to_rear_face": {
                "normal_coordinate_m": quantile_summary(normal_coordinate[selected]),
                "lateral_normalized": quantile_summary(lateral_normalized[selected]),
                "vertical_normalized": quantile_summary(height_normalized[selected]),
                "palmar_normal_dot_measured_push_direction": quantile_summary(normal_push[selected]),
            },
        }
    return result


def target_support_contract(support: dict) -> dict:
    destination_width, destination_height = TARGET_BOX["dimensions_m"][1], TARGET_BOX["dimensions_m"][2]
    sides = {}
    failures = []
    for side in ("left", "right"):
        relative = support[side]["source_relative_to_rear_face"]
        lateral = relative["lateral_normalized"]
        vertical = relative["vertical_normalized"]
        mapped_lateral = {key: (value - .5) * destination_width for key, value in lateral.items()}
        mapped_height = {key: value * destination_height for key, value in vertical.items()}
        geometry_range = [mapped_height["p25"], mapped_height["p75"]]
        feasible_range = [max(PRIMARY_SUPPORT_HEIGHT_MIN_M, geometry_range[0]),
                          min(PRIMARY_SUPPORT_HEIGHT_MAX_M, geometry_range[1])]
        chosen = mapped_height["median"]
        side_ok = (PRIMARY_SUPPORT_HEIGHT_MIN_M <= chosen <= PRIMARY_SUPPORT_HEIGHT_MAX_M
                   and feasible_range[0] <= feasible_range[1])
        if not side_ok:
            failures.append({"side": side, "constraints": ["source_physical_palmar_support_vertical_mapping", "primary_rear_face_support_height_0_to_0p75m"], "mapped_median_m": chosen, "intersection_m": feasible_range})
        sides[side] = {
            "source_tangential_vertical_mapping": "S1T physical PALMAR_FACE support point in S1ZA push-lateral/up basis, normalized by the source box dimensions; not wrist center.",
            "target_rear_face_normal_coordinate_m": 0.0,
            "normal_coordinate_contract": "The target physical PALMAR_FACE support point is placed on the destination rear-face plane. Source support normal-coordinate statistics are retained only as source contact evidence; pelvis-to-rear-face standoff is copied without box-size scaling.",
            "source_support_normal_coordinate_m": relative["normal_coordinate_m"],
            "target_rear_face_lateral_coordinate_m": mapped_lateral,
            "target_primary_support_height_m": mapped_height,
            "geometry_derived_height_range_p25_p75_m": geometry_range,
            "hard_primary_rear_face_height_interval_m": [PRIMARY_SUPPORT_HEIGHT_MIN_M, PRIMARY_SUPPORT_HEIGHT_MAX_M],
            "feasible_intersection_m": feasible_range,
            "resolved_primary_support_height_m": chosen if side_ok else None,
            "feasible": side_ok,
        }
    return {"sides": sides, "feasible": not failures, "empty_intersection_failures": failures}


def candidate_record(row: dict, cluster: str, body_mapping: dict, asset_vertices: np.ndarray, d_min: float) -> dict:
    record = {"trajectory_id": row["trajectory_id"], "source_cluster": cluster, "source": source_summary(row)}
    finite_fields = ("object_forward_speed_mps", "object_vy_B_mps", "object_wz_B_radps", "pelvis_standoff_m", "active_segment_duration_s", "bilateral_contact_ratio_active")
    reasons = []
    try:
        finite = all(math.isfinite(number(row, field)) for field in finite_fields)
    except (KeyError, ValueError) as error:
        finite, reasons = False, [str(error)]
    active = row.get("status") == "ACTIVE_PUSH" and number(row, "active_segment_duration_s") >= .20
    bilateral = number(row, "bilateral_contact_ratio_active") == 1.0
    standoff = number(row, "pelvis_standoff_m")
    standoff_ok = standoff >= d_min
    high_edge = flag(row, "high_edge_like")
    parseable = False
    support, parse_reason = None, None
    if finite:
        try:
            support = source_physical_support(row, body_mapping, asset_vertices)
            parseable = True
        except Exception as error:  # a parse failure is an explicit hard-filter result, never guessed away
            parse_reason = f"{type(error).__name__}:{error}"
    if not active: reasons.append("NO_VALID_S1ZA_ACTIVE_PUSH_BILATERAL_SEGMENT")
    if not bilateral: reasons.append("BILATERAL_CONTACT_RATIO_ACTIVE_NOT_ONE")
    if not standoff_ok: reasons.append("STANDOFF_BELOW_DYNAMIC_LEG_SAFE_D_MIN")
    if not finite: reasons.append("INCOMPLETE_OR_NONFINITE_TRAJECTORY")
    if not parseable: reasons.append("EXISTING_S1ZB_RETARGET_PIPELINE_NOT_PARSEABLE:" + str(parse_reason))
    record.update({
        "hard_evidence": {"active_push_bilateral": active, "bilateral_contact_ratio_active": bilateral,
                          "canonical_standoff_ge_d_min": standoff_ok, "finite": finite,
                          "retarget_pipeline_parseable": parseable, "high_edge_like": high_edge},
        "hard_filter_base_pass": not reasons,
        "hard_filter_base_rejection_reasons": reasons,
        "physical_support_source_stats": support,
    })
    return record


def distance_to_centroid(row: dict, feature_names: list[str], mean: np.ndarray, std: np.ndarray, center: np.ndarray) -> float:
    vector = np.asarray([number(row, name) for name in feature_names], dtype=np.float64)
    standardized = (vector - mean) / std
    return float(np.linalg.norm(standardized - center))


def contract_for(record: dict, d_min: float) -> dict:
    standoff = safe_interval(number(record["source"], "pelvis_standoff_m"), d_min)
    support = target_support_contract(record["physical_support_source_stats"])
    failed = []
    if not standoff["feasible"]:
        failed.append({"domain": "standoff", "constraints": standoff["empty_intersection_constraints"]})
    if not support["feasible"]:
        failed.extend({"domain": "primary_contact_height", **item} for item in support["empty_intersection_failures"])
    return {
        "source_trajectory_id": record["trajectory_id"],
        "contract_feasibility": "PASS" if not failed else "FAIL",
        "failure_constraints": failed,
        "standoff": standoff,
        "primary_contact_height": support,
        "box": TARGET_BOX,
        "robot_and_action": {
            "palmar_face": "S1T canonical PALMAR_FACE unchanged; source physical support is a prior only and target legality must use the same frame.",
            "official_falcon_commit": "a967a6d8494f57777cf8d266a644ac8e45833301",
            "official_onnx": str(OFFICIAL_ONNX),
            "official_onnx_sha256_expected": EXPECTED_ONNX_SHA256,
            "official_onnx_sha256_observed": sha256(OFFICIAL_ONNX),
            "lower_action_dimensions": 15,
            "upper_action_dimensions": 14,
            "total_action_dimensions": 29,
            "action_scale": 0.25,
            "lower_target": "default_lower + 0.25 * a_lower",
            "upper_target": "q_ref_upper + 0.25 * a_upper",
            "forbidden_composition": "candidate_q + policy_action",
        },
        "future_training_static_contract_only": {
            "separate_lower_upper_rewards": True, "separate_lower_upper_critics": True,
            "separate_returns": True, "separate_GAE": True, "separate_PPO_losses": True,
            "terminated_no_bootstrap": True, "truncated_bootstraps_terminal_observation_value": True,
            "lower_lr": "Reuse current audited configuration; not modified by this preflight.",
        },
        "scope": "Static offline reference contract only. No retarget solver, dynamic rollout, Isaac, PPO, or FALCON update was run.",
    }


def audit_rows(records: list[dict], pool: str) -> list[dict]:
    output = []
    for item in records:
        source = item["source"]
        output.append({
            "pool": pool, "trajectory_id": item["trajectory_id"], "cluster": item["source_cluster"],
            "vx_forward_mps": source["object_forward_speed_mps"], "abs_vy_mps": abs(float(source["object_vy_B_mps"])),
            "abs_wz_radps": abs(float(source["object_wz_B_radps"])), "standoff_m": source["pelvis_standoff_m"],
            "bilateral_valid": item["hard_evidence"]["bilateral_contact_ratio_active"],
            "high_edge_like": item["hard_evidence"]["high_edge_like"],
            "base_hard_filter_pass": item["hard_filter_base_pass"],
            "rejection_reason": "|".join(item["hard_filter_base_rejection_reasons"]),
            "distance_to_D1_centroid": item.get("distance_to_D1_centroid"),
            "distance_to_D3_centroid": item.get("distance_to_D3_centroid"),
        })
    return output


def write_audit_csv(path: Path, rows: list[dict]) -> None:
    fields = ("pool", "trajectory_id", "cluster", "vx_forward_mps", "abs_vy_mps", "abs_wz_radps", "standoff_m", "bilateral_valid", "high_edge_like", "base_hard_filter_pass", "rejection_reason", "distance_to_D1_centroid", "distance_to_D3_centroid")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader(); writer.writerows(rows)


def main() -> int:
    args = parse_args()
    s1za, run_root, s1v = args.s1za_root.resolve(), args.run_root.resolve(), args.s1v_envelope.resolve()
    run_root.mkdir(parents=True, exist_ok=False)
    summary = json.loads((s1za / "s1za_cluster_summary.json").read_text())
    contract = json.loads((s1za / "s1za_dataset_contract.json").read_text())
    posture_statistics = json.loads((s1za / "s1za_posture_statistics.json").read_text())
    envelope = json.loads(s1v.read_text())
    if summary.get("status") != "PASS" or contract.get("status") != "PASS" or posture_statistics.get("status") != "PASS":
        raise RuntimeError("S1ZA_RESULT_NOT_PASS")
    d_min = float(envelope["gait_envelope"]["d_min_surface_to_pelvis_m"])
    if abs(d_min - .2760764818662832) > 1.e-12:
        raise RuntimeError("S1V_D_MIN_UNEXPECTED")
    mapping = contract["body_order"]
    if mapping["link_to_body_index"].get("pelvis") != 0:
        raise RuntimeError("S1ZA_PELVIS_MAPPING_UNRESOLVED")
    if any(f"{side}_rubber_hand" not in mapping["link_to_body_index"] for side in ("left", "right")):
        raise RuntimeError("S1ZA_RUBBER_HAND_MAPPING_UNRESOLVED")
    with (s1za / "s1za_per_trajectory_posture.csv").open(newline="") as stream:
        rows = {row["trajectory_id"]: row for row in csv.DictReader(stream)}
    clusters = {cluster["label"]: cluster for cluster in summary["clusters"]}
    membership = {trajectory_id: label for label, cluster in clusters.items() for trajectory_id in cluster["member_trajectory_ids"]}
    vertices = parse_obj_vertices(Path(contract["object"]["asset"]))

    standoff_semantics = {
        "status": "PASS",
        "unified_quantity": "d = (p_rear_face - p_pelvis) dot n_push",
        "source_S1ZA": {
            "robot_reference": "resolved pelvis body index 0", "rear_face": "minimum source box projection along measured ACTIVE_PUSH direction",
            "formula": "lower_push_coordinate - pelvis_push_coordinate", "positive_direction": "pelvis behind the rear pushing face", "scale": 1.0, "offset_m": 0.0,
        },
        "target_S1V": {
            "robot_reference": "pelvis origin", "rear_face": "plane at pelvis-frame +X d_min",
            "formula": "(p_rear_face - p_pelvis) dot pelvis_forward_plus_X", "positive_direction": "rear face ahead of pelvis", "scale": 1.0, "offset_m": 0.0,
        },
        "conversion": "At static retarget, align target pelvis +X with straight-push n_push. Then S1ZA d equals S1V d exactly: d_target = d_S1ZA; no dimension scaling and no additive offset.",
        "validation": "Both use pelvis (not root link/wrist), the rear pushing plane, and the same signed forward normal after alignment. Source yaw is only a warm-start prior and is not copied as target world yaw.",
        "d_min_m": d_min,
    }

    near_entries = summary["five_stable_bilateral_trajectories_speed_closest_to_0p3"]
    near_ids = [entry["trajectory_id"] for entry in near_entries]
    if len(near_ids) != 5 or len(set(near_ids)) != 5:
        raise RuntimeError("S1ZA_NEAR_0P3_POOL_NOT_EXACTLY_FIVE")
    h_records = [candidate_record(rows[trajectory_id], membership.get(trajectory_id, "UNASSIGNED"), mapping, vertices, d_min) for trajectory_id in near_ids]
    for record in h_records:
        record["hard_filter_pass"] = bool(record["hard_filter_base_pass"] and record["hard_evidence"]["high_edge_like"])
        record["hard_filter_rejection_reasons"] = list(record["hard_filter_base_rejection_reasons"])
        if not record["hard_evidence"]["high_edge_like"]:
            record["hard_filter_rejection_reasons"].append("NOT_S1ZA_HIGH_EDGE_LIKE")
    h_survivors = [record for record in h_records if record["hard_filter_pass"]]
    h_selected = min(h_survivors, key=lambda item: (
        abs(number(item["source"], "object_forward_speed_mps") - TARGET_VX_MPS),
        abs(number(item["source"], "object_vy_B_mps")), abs(number(item["source"], "object_wz_B_radps")), item["trajectory_id"],
    )) if h_survivors else None
    h_selection = {
        "stage": "S1ZB_REVISION_PREFLIGHT", "pool_definition": "Exact saved S1ZA five trajectory-equal ACTIVE_PUSH samples closest to 0.3 m/s; no expansion to 165.",
        "hard_filter": ["valid_ACTIVE_PUSH_bilateral", f"canonical_standoff_ge_{d_min:.15f}m", "S1ZA_HIGH_EDGE_LIKE", "complete_finite", "existing_S1ZB_retarget_pipeline_parseable"],
        "ranking": ["min_abs(vx_forward-0.3)", "min_abs(vy_B)", "min_abs(wz_B)", "trajectory_id_tie_break"],
        "candidates": h_records, "survivor_count": len(h_survivors),
        "selection_status": "SELECTED" if h_selected else "NONE", "selected": h_selected,
    }

    d1 = clusters.get("D1")
    if d1 is None or len(d1["member_trajectory_ids"]) != 15:
        raise RuntimeError("S1ZA_ORIGINAL_D1_NOT_15_MEMBERS")
    feature_names = list(summary["feature_names"])
    mean = np.asarray(summary["feature_standardization"]["mean"], dtype=np.float64)
    std = np.asarray(summary["feature_standardization"]["std"], dtype=np.float64)
    d1_center = np.asarray(d1["centroid_standardized"], dtype=np.float64)
    d3_center = np.asarray(clusters["D3"]["centroid_standardized"], dtype=np.float64) if "D3" in clusters else None
    d1_records = [candidate_record(rows[trajectory_id], "D1", mapping, vertices, d_min) for trajectory_id in d1["member_trajectory_ids"]]
    for record in d1_records:
        record["known_invalid_rear_push_evidence"] = {
            "passes": True,
            "basis": "No explicit non-rear-push/invalid-contact annotation exists in S1ZA for this record; this is not a claim of finger or palm legality.",
        }
        record["hard_filter_pass"] = bool(record["hard_filter_base_pass"] and record["known_invalid_rear_push_evidence"]["passes"])
        record["hard_filter_rejection_reasons"] = list(record["hard_filter_base_rejection_reasons"])
        record["distance_to_D1_centroid"] = distance_to_centroid(rows[record["trajectory_id"]], feature_names, mean, std, d1_center)
        record["distance_to_D3_centroid"] = None if d3_center is None else distance_to_centroid(rows[record["trajectory_id"]], feature_names, mean, std, d3_center)
    d1_survivors = [record for record in d1_records if record["hard_filter_pass"]]
    f_selected = min(d1_survivors, key=lambda item: (item["distance_to_D1_centroid"], item["trajectory_id"])) if d1_survivors else None
    after_active = sum(item["hard_evidence"]["active_push_bilateral"] and item["hard_evidence"]["bilateral_contact_ratio_active"] for item in d1_records)
    after_standoff = sum(item["hard_evidence"]["active_push_bilateral"] and item["hard_evidence"]["bilateral_contact_ratio_active"] and item["hard_evidence"]["canonical_standoff_ge_d_min"] for item in d1_records)
    after_finite = sum(item["hard_evidence"]["active_push_bilateral"] and item["hard_evidence"]["bilateral_contact_ratio_active"] and item["hard_evidence"]["canonical_standoff_ge_d_min"] and item["hard_evidence"]["finite"] for item in d1_records)
    f_selection = {
        "stage": "S1ZB_REVISION_PREFLIGHT", "pool_definition": "Exact original S1ZA D1 membership (15 real trajectories); no synthetic posture and no pool expansion.",
        "hard_filter": ["original_D1_member", "valid_ACTIVE_PUSH_bilateral", f"canonical_standoff_ge_{d_min:.15f}m", "complete_finite", "existing_real_hand_retarget_pipeline_parseable", "no_known_explicit_invalid_rear_push_evidence"],
        "centroid_distance": {"feature_names": feature_names, "standardization": summary["feature_standardization"], "D1_centroid_standardized": d1["centroid_standardized"], "D3_centroid_standardized": None if d3_center is None else clusters["D3"]["centroid_standardized"], "rule": "exact saved S1ZA scaler/centroids; KMeans was not rerun"},
        "filter_counts": {"D1_total": 15, "after_active_bilateral": after_active, "after_standoff": after_standoff, "after_finite": after_finite, "after_parse_and_invalid_evidence": len(d1_survivors)},
        "D1_max_standoff_m": max(number(item["source"], "pelvis_standoff_m") for item in d1_records), "d_min_m": d_min,
        "gap_m_if_all_below_d_min": max(0.0, d_min - max(number(item["source"], "pelvis_standoff_m") for item in d1_records)),
        "candidates": d1_records, "survivor_count": len(d1_survivors), "selection_status": "SELECTED" if f_selected else "NONE", "selected": f_selected,
        "none_classification": None if f_selected else "D1_FLEXED_COMPARATOR_OUTSIDE_LEG_SAFE_DOMAIN",
    }

    h_contract = contract_for(h_selected, d_min) if h_selected else None
    f_contract = contract_for(f_selected, d_min) if f_selected else None
    h_status = "PASS" if h_contract and h_contract["contract_feasibility"] == "PASS" else ("NONE" if h_selected is None else "FAIL")
    f_status = "PASS" if f_contract and f_contract["contract_feasibility"] == "PASS" else "NONE"
    if h_status != "PASS":
        decision = {"S1ZB_REVISED_REFERENCE_CONTRACT": "FAIL", "NEXT_ACTION": "STOP", "blocker_classification": "CONTACT" if h_selected else "DATA", "reason": "H_SAFE is absent or its resolved hard contract is infeasible; no training is authorized."}
    elif f_status == "PASS":
        decision = {"S1ZB_REVISED_REFERENCE_CONTRACT": "PASS", "NEXT_ACTION": "H_SAFE_VS_F_SAFE_FIXED_CONTACT_PPO_PILOT", "blocker_classification": None, "reason": "Both selected real trajectory priors pass the offline hard contract. PPO remains prohibited this turn."}
    else:
        decision = {"S1ZB_REVISED_REFERENCE_CONTRACT": "PASS_H_ONLY", "NEXT_ACTION": "H_SAFE_SHORT_FIXED_CONTACT_PPO_PILOT", "blocker_classification": None, "reason": "H passes; the D1 flexed comparator has no usable resolved safe contract. This is one recommendation only; PPO remains prohibited this turn."}
    final_contract = {
        "stage": "S1ZB_REVISION_PREFLIGHT", "mode": "offline_only", "prohibited_work_not_started": ["PPO", "10_min_pilot", "Isaac_dynamic_rollout", "large_posture_search", "FALCON_training", "PALMAR_FACE_modification"],
        "authoritative_inputs": {"s1za_root": str(s1za), "s1v_envelope": str(s1v), "old_s1zb_reference": str(REPO.parent / "runs" / "push_falcon_s1zb_20260816_165206"), "standoff_semantics": standoff_semantics},
        "H_SAFE": {"status": h_status, "selection": h_selected, "resolved_numeric_contract": h_contract},
        "F_SAFE": {"status": f_status, "selection": f_selected, "resolved_numeric_contract": f_contract, "none_classification": f_selection["none_classification"] if f_selected is None else ("F_SELECTED_BUT_CONTACT_CONTRACT_INFEASIBLE" if f_status == "NONE" else None)},
        "decision": decision,
    }
    write_json(run_root / "h_safe_selection.json", h_selection)
    write_json(run_root / "f_safe_selection.json", f_selection)
    write_json(run_root / "s1zb_revised_reference_contract.json", final_contract)
    write_audit_csv(run_root / "s1zb_revision_candidate_audit.csv", audit_rows(h_records, "H_NEAR_0P3_5") + audit_rows(d1_records, "F_D1_15"))
    write_json(run_root / "RETURN_TO_CHAT.json", {
        "RUN_ROOT": str(run_root), "STANDOFF_SEMANTICS": standoff_semantics["status"], "H_SAFE_STATUS": h_status,
        "H_SAFE": None if h_selected is None else h_selected["trajectory_id"], "F_SAFE_STATUS": f_status,
        "F_SAFE": None if f_status != "PASS" else f_selected["trajectory_id"],
        "S1ZB_REVISED_REFERENCE_CONTRACT": decision["S1ZB_REVISED_REFERENCE_CONTRACT"], "NEXT_ACTION": decision["NEXT_ACTION"],
        "BLOCKER_CLASSIFICATION": decision["blocker_classification"], "NO_TRAINING_OR_SIMULATION_STARTED": True,
    })
    print("STANDOFF_SEMANTICS=PASS")
    print("H_SAFE_STATUS=" + h_status)
    print("F_SAFE_STATUS=" + f_status)
    print("S1ZB_REVISED_REFERENCE_CONTRACT=" + decision["S1ZB_REVISED_REFERENCE_CONTRACT"])
    print("NEXT_ACTION=" + decision["NEXT_ACTION"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
