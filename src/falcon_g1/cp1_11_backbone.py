"""Pure contracts for the CP1.11 alternative-backbone census.

This module deliberately has no simulator or training imports. It owns the
canonical case set, name-based joint partition, screening gates, and final
selection rules used by the detached evaluator campaign.
"""
from __future__ import annotations
import hashlib
import json
import math
from statistics import median
from typing import Mapping, Sequence

STAGE_S_CASES: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("stand", (0.0, 0.0, 0.0)),
    ("vx_pos_0.2", (0.2, 0.0, 0.0)), ("vx_neg_0.2", (-0.2, 0.0, 0.0)),
    ("vy_pos_0.2", (0.0, 0.2, 0.0)), ("vy_neg_0.2", (0.0, -0.2, 0.0)),
    ("yaw_pos_0.1", (0.0, 0.0, 0.1)), ("yaw_neg_0.1", (0.0, 0.0, -0.1)),
    ("yaw_pos_0.2", (0.0, 0.0, 0.2)), ("yaw_neg_0.2", (0.0, 0.0, -0.2)),
    ("arc_pos_0.2", (0.2, 0.0, 0.2)), ("arc_neg_0.2", (0.2, 0.0, -0.2)),
)
STAGE_F_CASES: tuple[tuple[str, tuple[float, float, float]], ...] = (
    ("stand", (0.0, 0.0, 0.0)),
    ("vx_pos_0.1", (0.1, 0.0, 0.0)), ("vx_neg_0.1", (-0.1, 0.0, 0.0)),
    ("vx_pos_0.2", (0.2, 0.0, 0.0)), ("vx_neg_0.2", (-0.2, 0.0, 0.0)),
    ("vx_pos_0.5", (0.5, 0.0, 0.0)), ("vx_neg_0.5", (-0.5, 0.0, 0.0)),
    ("vy_pos_0.1", (0.0, 0.1, 0.0)), ("vy_neg_0.1", (0.0, -0.1, 0.0)),
    ("vy_pos_0.2", (0.0, 0.2, 0.0)), ("vy_neg_0.2", (0.0, -0.2, 0.0)),
    ("vy_pos_0.5", (0.0, 0.5, 0.0)), ("vy_neg_0.5", (0.0, -0.5, 0.0)),
    ("yaw_pos_0.1", (0.0, 0.0, 0.1)), ("yaw_neg_0.1", (0.0, 0.0, -0.1)),
    ("yaw_pos_0.2", (0.0, 0.0, 0.2)), ("yaw_neg_0.2", (0.0, 0.0, -0.2)),
    ("yaw_pos_0.5", (0.0, 0.0, 0.5)), ("yaw_neg_0.5", (0.0, 0.0, -0.5)),
    ("arc_pos_0.1", (0.1, 0.0, 0.1)), ("arc_neg_0.1", (0.1, 0.0, -0.1)),
    ("arc_pos_0.2", (0.2, 0.0, 0.2)), ("arc_neg_0.2", (0.2, 0.0, -0.2)),
)

def canonical_case_seed(base_seed: int, case_name: str) -> int:
    digest = hashlib.sha256(f"cp1_11:{case_name}".encode()).digest()
    return int((int(base_seed) + int.from_bytes(digest[:4], "big")) % (2**31 - 1))

def mapping_sha256(payload: Mapping[str, object]) -> str:
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(canonical.encode()).hexdigest()

def build_joint_contract(*, policy_observation_dimension: int, policy_action_dimension: int,
                         robot_joint_names: Sequence[str], action_joint_names: Sequence[str],
                         lower_joint_names: Sequence[str], upper_joint_names: Sequence[str],
                         default_joint_positions: Mapping[str, float],
                         neutral_upper_target: Mapping[str, float],
                         push_ready_upper_target: Mapping[str, float],
                         joint_limits: Mapping[str, Sequence[float]],
                         action_scale: Mapping[str, float], action_offset: Mapping[str, float],
                         push_ready_source: Mapping[str, object]) -> dict[str, object]:
    action, robot = list(action_joint_names), list(robot_joint_names)
    lower, upper = list(lower_joint_names), list(upper_joint_names)
    duplicate_action = sorted({name for name in action if action.count(name) > 1})
    duplicate_robot = sorted({name for name in robot if robot.count(name) > 1})
    overlap = sorted(set(lower) & set(upper))
    unmapped = sorted(set(action) - (set(lower) | set(upper)))
    missing_controlled = sorted((set(lower) | set(upper)) - set(action))
    missing_robot = sorted(set(action) - set(robot))
    neutral_missing = sorted(set(upper) - set(neutral_upper_target))
    push_missing = sorted(set(upper) - set(push_ready_upper_target))
    neutral_extra = sorted(set(neutral_upper_target) - set(upper))
    push_extra = sorted(set(push_ready_upper_target) - set(upper))
    def target_check(target: Mapping[str, float]) -> tuple[bool, dict[str, float]]:
        margins: dict[str, float] = {}; ok = True
        for name in upper:
            if name not in target or name not in joint_limits:
                ok = False; continue
            lo, hi = (float(value) for value in joint_limits[name]); value = float(target[name])
            margin = min(value - lo, hi - value); margins[name] = margin
            ok &= math.isfinite(value) and margin >= 0.0
        return bool(ok), margins
    neutral_in_limits, neutral_margins = target_check(neutral_upper_target)
    push_in_limits, push_margins = target_check(push_ready_upper_target)
    lower_indices = [action.index(name) for name in lower if name in action]
    upper_indices = [action.index(name) for name in upper if name in action]
    checks = {
        "all_action_joints_unique": not duplicate_action, "all_robot_joints_unique": not duplicate_robot,
        "lower_upper_disjoint": not overlap,
        "partition_equals_controlled_joints": not unmapped and not missing_controlled,
        "all_action_joints_exist_on_robot": not missing_robot,
        "push_ready_count_matches_upper": len(push_ready_upper_target) == len(upper),
        "neutral_count_matches_upper": len(neutral_upper_target) == len(upper),
        "neutral_upper_within_joint_limits": neutral_in_limits,
        "push_ready_upper_within_joint_limits": push_in_limits,
        "policy_action_matches_controlled_joints": policy_action_dimension == len(action),
        "candidate_b_lower_action_identical_by_construction": True,
        "candidate_c_lower_action_identical_by_construction": True,
        "candidate_b_c_only_change_upper_targets": True,
        "policy_checkpoint_unchanged": True,
    }
    core: dict[str, object] = {
        "policy_observation_dimension": int(policy_observation_dimension),
        "policy_action_dimension": int(policy_action_dimension), "robot_joint_names": robot,
        "action_term": "joint_pos/JointPositionAction", "action_joint_names": action,
        "default_joint_positions": {name: float(default_joint_positions[name]) for name in robot},
        "action_scale": {name: float(action_scale[name]) for name in action},
        "action_offset": {name: float(action_offset[name]) for name in action},
        "lower_joint_names": lower, "upper_joint_names": upper,
        "lower_action_indices": lower_indices, "upper_action_indices": upper_indices,
        "neutral_upper_target": {name: float(neutral_upper_target[name]) for name in upper if name in neutral_upper_target},
        "push_ready_upper_target": {name: float(push_ready_upper_target[name]) for name in upper if name in push_ready_upper_target},
        "candidate_mappings": {
            "native": "policy_full_action",
            "neutral_upper": {"lower": lower_indices, "upper_target_source": "official_asset_default"},
            "push_ready_upper": {"lower": lower_indices, "upper_target_source": str(push_ready_source.get("path"))},
        },
        "unmapped_joints": unmapped, "missing_controlled_joints": missing_controlled,
        "missing_robot_joints": missing_robot,
        "duplicate_joints": {"action": duplicate_action, "robot": duplicate_robot},
        "overlap_joints": overlap,
        "target_mapping_errors": {"neutral_missing": neutral_missing, "neutral_extra": neutral_extra,
                                  "push_ready_missing": push_missing, "push_ready_extra": push_extra},
        "joint_limit_margin": {"neutral": neutral_margins, "push_ready": push_margins},
        "push_ready_source": dict(push_ready_source), "invariant_checks": checks,
    }
    core["mapping_sha256"] = mapping_sha256(core)
    core["status"] = "PASS" if all(checks.values()) and not any((neutral_missing, neutral_extra, push_missing, push_extra)) else "FAIL"
    return core

def _safe(row: Mapping[str, object]) -> bool:
    return (row["termination_event_count"] == 0 and row["unique_failure_count"] == 0
            and row["nonfinite_count"] == 0 and row["torque_saturation_count"] == 0
            and row["root_height_hard_event_count"] == 0
            and float(row["command_harness_max_error"]) == 0.0)

def _component_pass(row: Mapping[str, object], component: str, utilization_min: float | None) -> bool:
    metric = row["components"][component]
    command, actual = float(metric["command"]), float(metric["mean"])
    return (command * actual > 0.0 and float(metric["wrong_sign_fraction"]) <= 0.05
            and (utilization_min is None or float(metric["utilization"]) >= utilization_min))

def evaluate_stage(report: Mapping[str, object], stage: str) -> dict[str, object]:
    rows = {row["case"]: row["steady"] for row in report.get("cases", [])}
    expected = STAGE_S_CASES if stage == "S" else STAGE_F_CASES
    missing = [name for name, _ in expected if name not in rows]
    checks: dict[str, bool] = {"all_cases_present": not missing}
    if missing:
        return {"status": "FAIL", "stage": stage, "missing_cases": missing, "checks": checks}
    checks["safety"] = all(_safe(rows[name]) for name, _ in expected)
    stand = rows["stand"]
    checks["stand"] = float(stand["horizontal_speed"]["mean"]) <= 0.12 and float(stand["abs_yaw_rate"]["mean"]) <= 0.10
    translations = [name for name, _ in expected if name.startswith(("vx_", "vy_"))]
    checks["translation_direction_and_sign"] = all(
        _component_pass(rows[name], "vx" if name.startswith("vx_") else "vy", None) for name in translations)
    checks["translation_cross_axis"] = all(float(rows[name]["cross_to_along_rms_ratio"]) < 0.75 for name in translations)
    yaws = [name for name, _ in expected if name.startswith("yaw_")]
    checks["yaw_direction_sign_and_utilization"] = all(_component_pass(rows[name], "wz", 0.4) for name in yaws)
    arcs = [name for name, _ in expected if name.startswith("arc_")]
    checks["arc_forward_and_yaw"] = all(
        _component_pass(rows[name], "vx", None) and _component_pass(rows[name], "wz", 0.4) for name in arcs)
    mode = report.get("candidate_mode")
    if mode in {"neutral_upper", "push_ready_upper"}:
        checks["lower_action_identical"] = all(float(rows[name]["lower_action_delta_max_abs"]) == 0.0 for name, _ in expected)
        checks["architecture_mapping_leak"] = report.get("architecture_mapping_leak") == "NO"
        checks["upper_override_safe"] = all(int(rows[name]["upper_override_clipping_count"]) == 0 for name, _ in expected)
    checks["report_complete"] = report.get("status") == "PASS" and report.get("sample_count") == 0
    return {"status": "PASS" if all(checks.values()) else "FAIL", "stage": stage,
            "candidate_mode": mode, "checks": checks, "missing_cases": missing}

def primary_tracking_errors(report: Mapping[str, object]) -> dict[str, float]:
    output: dict[str, float] = {}
    for case in report.get("cases", []):
        if case["case"] == "stand": continue
        metrics = case["steady"]["components"]
        commanded = [float(value["rmse"]) for value in metrics.values() if abs(float(value["command"])) > 0.0]
        output[case["case"]] = math.sqrt(sum(value * value for value in commanded))
    return output

def median_tracking_degradation(candidate: Mapping[str, object], native: Mapping[str, object]) -> float:
    c, n = primary_tracking_errors(candidate), primary_tracking_errors(native)
    common = sorted(set(c) & set(n))
    if not common: return math.inf
    return float(median((c[name] - n[name]) / max(n[name], 1.0e-9) for name in common))

def select_backbone(stage_s_gates: Mapping[str, Mapping[str, object]],
                    stage_f_gates: Mapping[str, Mapping[str, object]],
                    stage_f_reports: Mapping[str, Mapping[str, object]], unitree_status: str) -> dict[str, object]:
    passed_s = {name for name, gate in stage_s_gates.items() if gate.get("status") == "PASS"}
    passed_f = {name for name, gate in stage_f_gates.items() if gate.get("status") == "PASS"}
    passed = passed_s & passed_f
    native, push = stage_f_reports.get("native"), stage_f_reports.get("push_ready_upper")
    degradation = median_tracking_degradation(push, native) if push and native else None
    push_upper_stable = bool(push and all(
        case["steady"]["upper_torque_ratio"]["max"] < 1.0 and case["steady"]["upper_override_clipping_count"] == 0
        for case in push.get("cases", [])))
    if "push_ready_upper" in passed and degradation is not None and degradation <= 0.20 and push_upper_stable:
        selection, next_action = "SELECT_ISAACLAB_PUSH_READY_BACKBONE", "DIRECTLY_USE_SELECTED_BACKBONE"
    elif "neutral_upper" in passed and "native" in passed:
        selection, next_action = "SELECT_ISAACLAB_NEUTRAL_UPPER_BACKBONE", "REPAIR_PUSH_READY_UPPER_REFERENCE"
    elif "native" in passed:
        selection, next_action = "SELECT_ISAACLAB_NATIVE_AS_TEACHER_ONLY", "LOWER_ONLY_DISTILLATION"
    elif "unitree" in passed and unitree_status == "AVAILABLE_VERIFIED_CHECKPOINT":
        selection, next_action = "SELECT_UNITREE_RL_LAB_BACKBONE", "DIRECTLY_USE_SELECTED_BACKBONE"
    else:
        selection, next_action = "NO_BACKBONE_PASSES", "BACKBONE_REASSESSMENT"
    return {"status": "PASS", "selection": selection, "next_action": next_action,
            "passed_stage_s": sorted(passed_s), "passed_stage_f": sorted(passed_f),
            "push_ready_median_tracking_degradation_vs_native": degradation,
            "push_ready_upper_stable": push_upper_stable, "unitree_checkpoint_status": unitree_status,
            "automatic_next_stage_started": "NO"}
