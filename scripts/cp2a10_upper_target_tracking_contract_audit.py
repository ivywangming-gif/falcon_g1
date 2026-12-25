#!/usr/bin/env python3
"""CP2A10 upper-target interface/tracking audit using the frozen CP2A9 q."""

from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import shutil
import sys

import numpy as np

import cp2a7_no_box_video as base
import cp2a9_no_box_video as no_box
import cp2_full_wrist_posture_canary as cp2
from falcon_g1.cp1_policy import (
    ACTION_SCALE, ISAACLAB_JOINT_ORDER, ISAACLAB_TO_OFFICIAL,
    OBSERVATION_DIMS, OBSERVATION_ORDER, OFFICIAL_POLICY_JOINT_ORDER,
    OFFICIAL_TO_ISAACLAB, SINGLE_FRAME_DIM,
)

P10_ID = "CP2A10_CP2A9_TARGET"
SOURCE_STAGE = "CP2A9_NO_BOX_POINT_REACH_AND_STANDOFF_DIAGNOSIS"
OBSERVATION_REF_OFFSET = sum(
    OBSERVATION_DIMS[name] for name in OBSERVATION_ORDER
    if OBSERVATION_ORDER.index(name) < OBSERVATION_ORDER.index("ref_upper_dof_pos")
)
OBSERVATION_REF_SLICE = (
    4 * SINGLE_FRAME_DIM + OBSERVATION_REF_OFFSET,
    4 * SINGLE_FRAME_DIM + OBSERVATION_REF_OFFSET + 14,
)
UPPER_NAMES = list(OFFICIAL_POLICY_JOINT_ORDER[15:])
LATEST_AUDIT = None
AUDIT_RECORDS = []
AUDIT_JSONL_PATH = None


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def percentile(values, q):
    values = np.asarray(values, dtype=np.float64)
    return float(np.percentile(values, q)) if values.size else None


def max_abs(values):
    values = np.asarray(values, dtype=np.float64)
    return float(np.max(np.abs(values))) if values.size else None


def create_target_visuals(*args, **kwargs):
    return no_box.create_target_visuals(*args, **kwargs)


def audit_overlay(image, row, camera_name, cv2):
    image = cp2.draw_overlay(image, row, P10_ID, cv2)
    record = LATEST_AUDIT or {}
    q_error = np.asarray(record.get("q_error_actual_minus_desired_upper_14d", []), dtype=np.float64)
    obs_error = float(record.get("observation_ref_error_max_abs", float("nan")))
    route_error = float(record.get("final_target_route_error_max_abs", float("nan")))
    lines = [
        f"CP2A10 {camera_name} no box / no contact",
        f"root h={row['root_height_m']:.3f}m vz={row['root_vertical_velocity_mps']:.2f}m/s",
        f"q actual-desired max={max_abs(q_error):.4f} rad" if q_error.size else "q audit pending",
        f"observation ref={obs_error:.2e} final target route={route_error:.2e}",
        f"patch xyz L/R={row['left_position_error_m']:.3f}/{row['right_position_error_m']:.3f}m",
        f"palm normal L/R={row['left_palm_normal_error_deg']:.1f}/{row['right_palm_normal_error_deg']:.1f}deg",
        f"torque={row['torque_ratio_max']:.2f} phase={row['phase']}",
        "fixed CP2A9 q; official ONNX; upper residual enabled",
    ]
    start_y = 224
    overlay = image.copy()
    cv2.rectangle(overlay, (5, start_y - 14), (635, start_y + 18 * len(lines) + 8), (0, 0, 0), -1)
    image = cv2.addWeighted(overlay, 0.64, image, 0.36, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, start_y + 18 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.38,
                    (245, 245, 245), 1, cv2.LINE_AA)
    return image


def telemetry_hook(raw):
    """Capture the exact 40 Hz policy observation/target boundary."""
    global LATEST_AUDIT
    obs = np.asarray(raw["observation_575d"], dtype=np.float64).reshape(-1)
    fields_ref = np.asarray(raw["observation_fields"]["ref_upper_dof_pos"], dtype=np.float64)
    desired = fields_ref.copy()
    obs_ref = obs[OBSERVATION_REF_SLICE[0]:OBSERVATION_REF_SLICE[1]]
    action = np.asarray(raw["onnx_output_action_29d"], dtype=np.float64)
    final_target = np.asarray(raw["final_joint_target_official_29d"], dtype=np.float64)
    q_actual = np.asarray(raw["q_actual_official_29d"], dtype=np.float64)[15:]
    route = final_target[15:] - (desired + ACTION_SCALE * action[15:])
    result = {
        "step": int(raw["step"]), "time_s": float(raw["time_s"]), "phase": raw["phase"],
        "q_desired_upper_14d": desired, "q_actual_upper_14d": q_actual,
        "q_phase_reference_upper_14d": np.asarray(raw["q_desired_upper_14d"], dtype=np.float64),
        "q_error_actual_minus_desired_upper_14d": q_actual - desired,
        "q_observation_actual_official_29d": raw["q_observation_actual_official_29d"],
        "q_actual_isaac_29d": raw["q_actual_isaac_29d"],
        "onnx_output_action_29d": action, "onnx_output_action_upper_14d": action[15:],
        "final_target_upper_14d": final_target[15:],
        "final_target_minus_desired_upper_14d": final_target[15:] - desired,
        "final_target_route_error_upper_14d": route,
        "observation_ref_upper_dof_pos": obs_ref,
        "observation_fields_ref_upper_dof_pos": fields_ref,
        "observation_ref_error_max_abs": max_abs(obs_ref - fields_ref),
        "observation_ref_to_desired_max_abs": max_abs(obs_ref - desired),
        "final_target_route_error_max_abs": max_abs(route),
        "row": raw["row"],
    }
    LATEST_AUDIT = result
    AUDIT_RECORDS.append(result)
    if AUDIT_JSONL_PATH is not None:
        with AUDIT_JSONL_PATH.open("a") as stream:
            stream.write(json.dumps(clean(result), sort_keys=True) + "\n")


def mapping_contract():
    official_to_isaac = list(map(int, OFFICIAL_TO_ISAACLAB))
    isaac_to_official = list(map(int, ISAACLAB_TO_OFFICIAL))
    entries = []
    for upper_index, official_index in enumerate(range(15, 29)):
        isaac_index = isaac_to_official[official_index]
        entries.append({
            "upper_index": upper_index, "official_index": official_index,
            "official_joint": OFFICIAL_POLICY_JOINT_ORDER[official_index],
            "isaac_index": isaac_index, "isaac_joint": ISAACLAB_JOINT_ORDER[isaac_index],
            "sign": 1.0, "mapping_type": "name_permutation_no_sign_transform",
        })
    round_trip = list(np.asarray(official_to_isaac)[np.asarray(isaac_to_official)])
    return {
        "official_to_isaaclab": official_to_isaac,
        "isaaclab_to_official": isaac_to_official,
        "upper_joint_entries": entries,
        "sign_convention": "all +1.0; frozen runtime defines no sign transform",
        "round_trip_isaac_indices": list(map(int, round_trip)),
        "round_trip_pass": bool(np.array_equal(np.asarray(round_trip), np.arange(29))),
    }


def prepare_target(source_path: Path, run_root: Path):
    source = json.loads(source_path.read_text())
    if len(source.get("candidates", [])) != 1:
        raise RuntimeError("CP2A9_SINGLE_TARGET_REQUIRED")
    source_candidate = source["candidates"][0]
    q = np.asarray(source_candidate["q_14d"], dtype=np.float64)
    expected_q = np.asarray([-0.18, 0.1, 0.0, 0.5, 0.0, 0.0, 0.0,
                             -0.18, -0.1, 0.0, 0.5, 0.0, 0.0, 0.0])
    if q.shape != (14,) or not np.array_equal(q, expected_q):
        raise RuntimeError("CP2A9_TARGET_Q_CHANGED")
    target = copy.deepcopy(source)
    target["stage"] = "CP2A10_UPPER_TARGET_TRACKING_CONTRACT_AUDIT"
    target["source_stage"] = SOURCE_STAGE
    target["source_target_path"] = str(source_path)
    target["candidates"][0]["candidate_id"] = P10_ID
    target["candidates"][0]["cp2a9_source_candidate_id"] = source_candidate.get("candidate_id")
    target["candidates"][0]["target_q_reused_verbatim"] = True
    target_path = run_root / "cp2a10_target_payload.json"
    write_json(target_path, target)
    return target_path, source_candidate


def audit_rows():
    rows = []
    for record in AUDIT_RECORDS:
        row = record["row"]
        item = {key: value for key, value in record.items() if key != "row"}
        item.update({
            "left_xyz_error_W": row["left_xyz_error_W"],
            "right_xyz_error_W": row["right_xyz_error_W"],
            "left_position_error_m": row["left_position_error_m"],
            "right_position_error_m": row["right_position_error_m"],
            "left_palm_normal_error_deg": row["left_palm_normal_error_deg"],
            "right_palm_normal_error_deg": row["right_palm_normal_error_deg"],
            "left_finger_direction_error_deg": row["left_finger_direction_error_deg"],
            "right_finger_direction_error_deg": row["right_finger_direction_error_deg"],
            "left_forearm_downward_angle_deg": row["left_forearm_downward_angle_deg"],
            "right_forearm_downward_angle_deg": row["right_forearm_downward_angle_deg"],
            "root_height_m": row["root_height_m"],
            "root_vertical_velocity_mps": row["root_vertical_velocity_mps"],
            "root_roll_deg": row["root_roll_deg"],
            "root_pitch_deg": row["root_pitch_deg"],
            "root_yaw_deg": row["root_yaw_deg"],
            "left_foot_contact_force_N": row["left_foot_contact_force_N"],
            "right_foot_contact_force_N": row["right_foot_contact_force_N"],
            "left_foot_pitch_deg": row["left_foot_pitch_deg"],
            "right_foot_pitch_deg": row["right_foot_pitch_deg"],
            "torque_ratio_max": row["torque_ratio_max"],
            "runtime_self_collision": row["runtime_self_collision"],
            "finite": row["finite"],
        })
        rows.append(item)
    return rows


def joint_error_summary(mapping):
    summary = []
    for index, name in enumerate(UPPER_NAMES):
        desired = np.asarray([r["q_desired_upper_14d"][index] for r in AUDIT_RECORDS], dtype=np.float64)
        actual = np.asarray([r["q_actual_upper_14d"][index] for r in AUDIT_RECORDS], dtype=np.float64)
        error = actual - desired
        hold = np.asarray([r["phase"] == "CONTACT_POSTURE_HOLD" for r in AUDIT_RECORDS])
        transition = np.asarray([r["phase"] == "FULL_WRIST_TRANSITION" for r in AUDIT_RECORDS])
        if np.any(transition):
            actual_delta = actual[transition][-1] - actual[transition][0]
            desired_delta = desired[transition][-1] - desired[transition][0]
        else:
            actual_delta = desired_delta = 0.0
        direction = "NOT_APPLICABLE" if abs(desired_delta) <= 1e-5 else (
            "CORRECT" if actual_delta * desired_delta >= 0.0 else "OPPOSITE")
        summary.append({
            **mapping["upper_joint_entries"][index],
            "desired_final_rad": float(desired[-1]),
            "actual_final_rad": float(actual[-1]),
            "error_final_rad": float(error[-1]),
            "error_abs_max_rad": float(np.max(np.abs(error))),
            "error_abs_p95_rad": percentile(error[hold], 95) if np.any(hold) else percentile(error, 95),
            "actual_response_delta_rad": float(actual_delta),
            "desired_transition_delta_rad": float(desired_delta),
            "response_direction": direction,
        })
    return summary


def evaluate(source_candidate, rows, video_root, run_root, mapping):
    if not rows:
        raise RuntimeError("CP2A10_NO_TELEMETRY")
    hold = [r for r in AUDIT_RECORDS if r["phase"] == "CONTACT_POSTURE_HOLD"]
    default = [r for r in AUDIT_RECORDS if r["phase"] == "DEFAULT_HOLD"]
    observations = np.asarray([r["observation_ref_upper_dof_pos"] for r in AUDIT_RECORDS], dtype=np.float64)
    fields = np.asarray([r["observation_fields_ref_upper_dof_pos"] for r in AUDIT_RECORDS], dtype=np.float64)
    desired = np.asarray([r["q_desired_upper_14d"] for r in AUDIT_RECORDS], dtype=np.float64)
    actual = np.asarray([r["q_actual_upper_14d"] for r in AUDIT_RECORDS], dtype=np.float64)
    target_route = np.asarray([r["final_target_route_error_upper_14d"] for r in AUDIT_RECORDS], dtype=np.float64)
    all_root = np.asarray([r["row"]["root_height_m"] for r in AUDIT_RECORDS], dtype=np.float64)
    all_vz = np.asarray([r["row"]["root_vertical_velocity_mps"] for r in AUDIT_RECORDS], dtype=np.float64)
    default_root = np.asarray([r["row"]["root_height_m"] for r in default], dtype=np.float64)
    arm_records = [r for r in AUDIT_RECORDS if r["phase"] in ("FULL_WRIST_TRANSITION", "CONTACT_POSTURE_HOLD")]
    arm_root = np.asarray([r["row"]["root_height_m"] for r in arm_records], dtype=np.float64)
    startup_reference = float(all_root[0])
    arm_reference = float(arm_root[0])
    startup_drop = float(startup_reference - np.min(default_root))
    arm_drop = float(arm_reference - np.min(arm_root))

    obs_route_max = float(np.max(np.abs(observations - fields)))
    obs_target_max = float(np.max(np.abs(observations - desired)))
    target_route_max = float(np.max(np.abs(target_route)))
    interface_pass = bool(mapping["round_trip_pass"] and obs_route_max <= 1e-6 and
                          obs_target_max <= 1e-6 and target_route_max <= 1e-6)
    hold_actual = np.asarray([r["q_actual_upper_14d"] for r in hold], dtype=np.float64)
    hold_desired = np.asarray([r["q_desired_upper_14d"] for r in hold], dtype=np.float64)
    hold_q_error = hold_actual - hold_desired
    hold_left_pos = [r["row"]["left_position_error_m"] for r in hold]
    hold_right_pos = [r["row"]["right_position_error_m"] for r in hold]
    tracking_pass = bool(hold and max_abs(hold_q_error) <= 0.04 and
                         max(percentile(hold_left_pos, 95), percentile(hold_right_pos, 95)) <= 0.04)
    classification = "UPPER_TARGET_INTERFACE_ERROR" if not interface_pass else (
        "UPPER_TARGET_TRACKING_PASS" if tracking_pass else "UPPER_TARGET_TRACKING_LIMIT")
    termination = next((r["row"].get("termination") for r in AUDIT_RECORDS if r["row"].get("termination")), None)
    summary = joint_error_summary(mapping)
    report = {
        "stage": "CP2A10_UPPER_TARGET_TRACKING_CONTRACT_AUDIT",
        "classification": classification,
        "source_stage": SOURCE_STAGE,
        "source_target_candidate_id": source_candidate.get("candidate_id"),
        "target_q_reused_verbatim": True,
        "new_ik_started": False, "physical_box_used": False,
        "contact_started": False, "training_started": False,
        "timeline_s": {"default_hold": 3.0, "full_wrist_transition": 5.0, "contact_posture_hold": 4.0},
        "telemetry_hz": 40, "telemetry_count": len(rows),
        "observation_ref_upper_slice": list(OBSERVATION_REF_SLICE),
        "observation_ref_upper_route_pass": bool(obs_route_max <= 1e-6),
        "observation_ref_upper_to_desired_max_abs": obs_target_max,
        "observation_fields_to_observation_max_abs": obs_route_max,
        "final_target_route_max_abs": target_route_max,
        "mapping": mapping,
        "startup_root_reference_m": startup_reference,
        "startup_root_drop_m": startup_drop,
        "arm_transition_root_reference_m": arm_reference,
        "arm_transition_root_drop_m": arm_drop,
        "arm_transition_root_drop_excludes_startup": True,
        "root_height_min_m": float(np.min(all_root)),
        "root_vertical_velocity_min_mps": float(np.min(all_vz)),
        "root_vertical_velocity_max_abs_mps": float(np.max(np.abs(all_vz))),
        "foot_contact_present": bool(any(r["row"]["left_foot_contact_force_N"] > 0.0 or r["row"]["right_foot_contact_force_N"] > 0.0 for r in AUDIT_RECORDS)),
        "left_foot_contact_force_max_N": float(max(r["row"]["left_foot_contact_force_N"] for r in AUDIT_RECORDS)),
        "right_foot_contact_force_max_N": float(max(r["row"]["right_foot_contact_force_N"] for r in AUDIT_RECORDS)),
        "q_tracking_hold_abs_max_rad": max_abs(hold_q_error),
        "q_tracking_hold_abs_p95_rad": percentile(np.abs(hold_q_error), 95),
        "left_patch_fk_position_error_p95_m": percentile(hold_left_pos, 95),
        "right_patch_fk_position_error_p95_m": percentile(hold_right_pos, 95),
        "left_patch_fk_position_error_final_m": hold[-1]["row"]["left_position_error_m"] if hold else None,
        "right_patch_fk_position_error_final_m": hold[-1]["row"]["right_position_error_m"] if hold else None,
        "left_palm_normal_error_p95_deg": percentile([r["row"]["left_palm_normal_error_deg"] for r in hold], 95),
        "right_palm_normal_error_p95_deg": percentile([r["row"]["right_palm_normal_error_deg"] for r in hold], 95),
        "left_finger_direction_error_p95_deg": percentile([r["row"]["left_finger_direction_error_deg"] for r in hold], 95),
        "right_finger_direction_error_p95_deg": percentile([r["row"]["right_finger_direction_error_deg"] for r in hold], 95),
        "torque_ratio_max": float(max(r["row"]["torque_ratio_max"] for r in AUDIT_RECORDS)),
        "self_collision": bool(any(r["row"]["runtime_self_collision"] for r in AUDIT_RECORDS)),
        "nonfinite": bool(any(not r["row"]["finite"] for r in AUDIT_RECORDS)),
        "termination": termination,
        "non_timeout_termination": bool(termination),
        "tracking_pass_criteria": {"hold_q_abs_max_rad": 0.04, "patch_fk_position_p95_m": 0.04},
        "joint_error_summary": summary,
        "video_paths": {
            "overview": str(video_root / "CP2A10_overview.mp4"),
            "side": str(video_root / "CP2A10_side_contact.mp4"),
            "overview_side": str(video_root / "CP2A10_overview_side.mp4"),
        },
    }
    write_json(run_root / "cp2a10_upper_target_tracking_audit.json", report)
    write_json(video_root / "cp2a10_upper_target_tracking_audit.json", report)
    write_json(run_root / "cp2a10_time_series.json", {"type": report["stage"], "rows": rows})
    write_json(video_root / "cp2a10_time_series.json", {"type": report["stage"], "rows": rows})
    write_json(run_root / "cp2a10_joint_mapping.json", mapping)
    with (run_root / "cp2a10_joint_error_summary.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0].keys()))
        writer.writeheader(); writer.writerows(clean(summary))
    with (run_root / "cp2a10_joint_error_timeseries.csv").open("w", newline="") as stream:
        fields_csv = ["time_s", "phase", "observation_ref_error_max_abs", "final_target_route_error_max_abs",
                      "left_position_error_m", "right_position_error_m", "left_palm_normal_error_deg",
                      "right_palm_normal_error_deg", "root_height_m", "root_vertical_velocity_mps",
                      "torque_ratio_max", "q_desired_upper_14d", "q_actual_upper_14d",
                      "q_error_actual_minus_desired_upper_14d", "final_target_upper_14d"]
        writer = csv.DictWriter(stream, fieldnames=fields_csv); writer.writeheader()
        for item in rows:
            writer.writerow({field: json.dumps(clean(item[field])) if isinstance(item.get(field), (list, dict)) else item.get(field) for field in fields_csv})
    return report


def write_report(run_root, report, source_candidate):
    lines = [
        "# CP2A10 Upper Target Tracking Contract Audit", "",
        f"Classification: {report['classification']}", "",
        "The CP2A9 comfort FK target was reused verbatim. No IK, physical box, contact, pushing, training, or target scan was started.", "",
        "## Contract decision", "",
        f"- observation route: {report['observation_ref_upper_route_pass']}; observation slice: {report['observation_ref_upper_slice']}",
        f"- observation target max error: {report['observation_ref_upper_to_desired_max_abs']:.3e} rad",
        f"- final target route max error: {report['final_target_route_max_abs']:.3e} rad",
        f"- mapping round trip: {report['mapping']['round_trip_pass']}; sign convention: {report['mapping']['sign_convention']}",
        "",
        "## Root and support", "",
        f"- startup root drop: {report['startup_root_drop_m']:.6f} m; arm-transition baseline: {report['arm_transition_root_reference_m']:.6f} m",
        f"- arm-transition root drop: {report['arm_transition_root_drop_m']:.6f} m (startup drop excluded)",
        f"- root minimum: {report['root_height_min_m']:.6f} m; max |root vz|: {report['root_vertical_velocity_max_abs_mps']:.6f} m/s",
        f"- foot contact present: {report['foot_contact_present']}; max force L/R: {report['left_foot_contact_force_max_N']:.3f}/{report['right_foot_contact_force_max_N']:.3f} N",
        "",
        "## Why the patch error remains", "",
        "The target is present in the latest ONNX observation frame and the residual upper action is routed into the final target in the expected official order. Therefore, when the contract checks pass, the remaining actual q and FK error is policy/PID tracking behavior rather than an observation or permutation loss.",
        f"Final hold actual-minus-desired upper-q max error: {report['q_tracking_hold_abs_max_rad']:.6f} rad; FK patch p95 error: {report['left_patch_fk_position_error_p95_m']:.6f}/{report['right_patch_fk_position_error_p95_m']:.6f} m (L/R).",
        "",
        "## Joint error table", "",
        "| joint | Isaac index | desired final (rad) | actual final (rad) | final error (rad) | hold p95 abs error (rad) | response |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    for item in report["joint_error_summary"]:
        lines.append(f"| {item['official_joint']} | {item['isaac_index']} | {item['desired_final_rad']:.6f} | {item['actual_final_rad']:.6f} | {item['error_final_rad']:.6f} | {item['error_abs_p95_rad']:.6f} | {item['response_direction']} |")
    lines += [
        "", "## Evidence", "",
        f"- source target q: {source_candidate['q_14d']}",
        f"- overview: {report['video_paths']['overview']}",
        f"- side: {report['video_paths']['side']}",
        f"- composite: {report['video_paths']['overview_side']}",
        f"- time series: {run_root / 'cp2a10_time_series.json'}",
        f"- joint CSV: {run_root / 'cp2a10_joint_error_summary.csv'}",
        "",
    ]
    (run_root / "cp2a10_upper_target_tracking_report.md").write_text("\n".join(lines))


def postprocess(run_root, video_root, status_path, report):
    names = {
        "CP2A7_overview.mp4": "CP2A10_overview.mp4",
        "CP2A7_side_contact.mp4": "CP2A10_side_contact.mp4",
        "CP2A7_overview_side.mp4": "CP2A10_overview_side.mp4",
    }
    for old, new in names.items():
        source = video_root / old
        if not source.exists():
            raise RuntimeError(f"MISSING_VIDEO:{source}")
        shutil.copy2(source, video_root / new)
    for old, new in {
        "CP2A7_overview_first.png": "CP2A10_overview_first.png",
        "CP2A7_overview_middle.png": "CP2A10_overview_middle.png",
        "CP2A7_overview_last.png": "CP2A10_overview_last.png",
        "CP2A7_side_contact_first.png": "CP2A10_side_contact_first.png",
        "CP2A7_side_contact_middle.png": "CP2A10_side_contact_middle.png",
        "CP2A7_side_contact_last.png": "CP2A10_side_contact_last.png",
    }.items():
        source = video_root / old
        if source.exists():
            shutil.copy2(source, video_root / new)
    import cv2
    checks = {}
    for key, filename in (
        ("overview", "CP2A10_overview.mp4"),
        ("side", "CP2A10_side_contact.mp4"),
        ("overview_side", "CP2A10_overview_side.mp4"),
    ):
        path = video_root / filename
        checks[key] = {"decode": base.decode_check(path, cv2), "ffprobe": base.ffprobe_check(path)}
    report["video_checks"] = checks
    report["video_contract_pass"] = all(
        check["ffprobe"].get("nb_video_streams") == 1 and
        check["ffprobe"].get("codec_name") == "h264" and
        check["ffprobe"].get("width", 0) >= 640 and check["ffprobe"].get("height", 0) >= 480 and
        check["ffprobe"].get("duration_s", 0.0) >= 12.0 and
        all(check["decode"].get("first_middle_last_decoded", []))
        for check in checks.values()
    )
    write_json(run_root / "cp2a10_upper_target_tracking_audit.json", report)
    write_json(video_root / "cp2a10_upper_target_tracking_audit.json", report)
    write_json(video_root / "video_manifest.json", {
        "type": report["stage"], "candidate_id": P10_ID,
        "target_q_reused_verbatim": True, "physical_box_used": False,
        "contact_started": False, "training_started": False, "fps": 40,
        "videos": report["video_paths"], "video_checks": checks,
    })
    status = {
        "STATUS": "CP2A10_COMPLETE", "CURRENT_STAGE": "CP2A10_COMPLETE",
        "CLASSIFICATION": report["classification"], "SIMULATOR": "ISAAC_SIM",
        "POLICY": "OFFICIAL_ONNX", "TRAINING_STARTED": "NO",
        "NEW_IK_STARTED": "NO", "PHYSICAL_BOX_USED": "NO",
        "DYNAMIC_CONTACT_STARTED": "NO", "TARGET_Q_SOURCE": SOURCE_STAGE,
        "TARGET_Q_REUSED_VERBATIM": "YES", "RUN_ROOT": str(run_root),
        "VIDEO_ROOT": str(video_root), "OVERVIEW_VIDEO": str(video_root / "CP2A10_overview.mp4"),
        "SIDE_VIDEO": str(video_root / "CP2A10_side_contact.mp4"),
        "COMPOSITE_VIDEO": str(video_root / "CP2A10_overview_side.mp4"),
        "VIDEO_FRAME_COUNT": len(AUDIT_RECORDS), "TELEMETRY_HZ": 40,
        "ARM_TRANSITION_ROOT_DROP_M": report["arm_transition_root_drop_m"],
        "STARTUP_ROOT_DROP_M": report["startup_root_drop_m"],
    }
    write_json(status_path, status)


def main():
    global AUDIT_JSONL_PATH
    parser = argparse.ArgumentParser()
    parser.add_argument("--postprocess-only", action="store_true")
    parser.add_argument("--raw-jsonl", type=Path)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--heartbeat-path", type=Path, required=True)
    parser.add_argument("--audit-path", type=Path, required=True)
    parser.add_argument("--target-path", type=Path, required=True)
    parsed = parser.parse_args()
    run_root = parsed.run_root.resolve()
    video_root = parsed.video_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    video_root.mkdir(parents=True, exist_ok=True)
    if parsed.postprocess_only:
        if parsed.raw_jsonl is None:
            raise RuntimeError("RAW_JSONL_REQUIRED")
        AUDIT_RECORDS.clear()
        with parsed.raw_jsonl.resolve().open() as stream:
            for line in stream:
                if line.strip():
                    AUDIT_RECORDS.append(json.loads(line))
        source_payload = json.loads(parsed.target_path.resolve().read_text())
        source_candidate = source_payload["candidates"][0]
        rows = audit_rows()
        mapping = mapping_contract()
        report = evaluate(source_candidate, rows, video_root, run_root, mapping)
        write_report(run_root, report, source_candidate)
        postprocess(run_root, video_root, parsed.status_path.resolve(), report)
        return 0
    target_path, source_candidate = prepare_target(parsed.target_path.resolve(), run_root)
    write_json(run_root / "cp2a9_target_source.json", {
        "path": str(parsed.target_path.resolve()), "candidate": source_candidate,
    })
    write_json(run_root / "upper_ik_mode_audit.json", json.loads(parsed.audit_path.read_text()))

    base.P1_ID = P10_ID
    AUDIT_JSONL_PATH = run_root / "cp2a10_raw_telemetry.jsonl"
    if AUDIT_JSONL_PATH.exists():
        AUDIT_JSONL_PATH.unlink()
    base.AUDIT_HOOK = telemetry_hook
    base.cp2.create_visuals = create_target_visuals
    base.draw_p1_overlay = audit_overlay
    cp2.DEFAULT_HOLD_S = 3.0
    cp2.TRANSITION_S = 5.0
    cp2.CONTACT_HOLD_S = 4.0
    cp2.TOTAL_S = 12.0
    cp2.TOTAL_STEPS = int(round(cp2.TOTAL_S / cp2.DT))
    base.TOTAL_STEPS = cp2.TOTAL_STEPS

    runner_argv = list(sys.argv)
    target_index = runner_argv.index("--target-path")
    runner_argv[target_index + 1] = str(target_path)
    sys.argv = runner_argv
    result = base.main()
    if result not in (None, 0):
        return int(result)
    rows = audit_rows()
    mapping = mapping_contract()
    report = evaluate(source_candidate, rows, video_root, run_root, mapping)
    write_report(run_root, report, source_candidate)
    postprocess(run_root, video_root, parsed.status_path.resolve(), report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
