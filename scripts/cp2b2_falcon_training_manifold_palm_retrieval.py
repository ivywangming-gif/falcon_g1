#!/usr/bin/env python3
"""Retrieve physical-palm postures from the frozen FALCON motion manifold."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
MOTION = FALCON / "humanoidverse/data/motions/g1_29dof/v1/accad_all.pkl"
G1_CONFIG = FALCON / "humanoidverse/config/robot/g1/g1_29dof_waist_fakehand.yaml"
SIM2REAL_CONFIG = FALCON / "sim2real/config/g1/g1_29dof_falcon.yaml"
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
FRAME_JSON = Path("/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json")
SETTLED_POSE_JSON = Path("/root/autodl-tmp/robotics/runs/cp2a12_forward_palm_positive_control_recheck_20260807_004000/cp2a12_positive_control_results.json")
DEFAULT_PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
DESIRED_NORMAL = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
DESIRED_DISTAL = np.asarray([0.0, 0.0, -1.0], dtype=np.float64)
UPPER_DOF_ORDER = (
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
MIRROR_SIGNS = np.asarray([1.0, -1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float64)
EE_OFFSETS = {
    "left": np.asarray([0.15, -0.075, 0.0], dtype=np.float64),
    "right": np.asarray([0.15, 0.075, 0.0], dtype=np.float64),
}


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


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def git_head(path: Path) -> str:
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        check=False,
    )
    return result.stdout.strip()


def normalize(value):
    value = np.asarray(value, dtype=np.float64)
    return value / max(float(np.linalg.norm(value)), 1e-12)


def angle_deg(first, second):
    return float(np.degrees(np.arccos(np.clip(np.dot(normalize(first), normalize(second)), -1.0, 1.0))))


def load_components():
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import cp2b_front_reach_flipped_palm_search as search
    import cp2b_physical_palm_frame_calibration as calibration
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK

    metadata, meshes = calibration.load_meshes()
    palms = {
        side: calibration.identify_palm(meshes["{}_rubber_hand".format(side)])
        for side in ("left", "right")
    }
    patches = search.make_patches(palms)
    solver = G1_29_ArmIK(
        Unit_Test=False,
        Visualization=False,
        robot_config={"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)},
    )
    settled = json.loads(SETTLED_POSE_JSON.read_text())
    T_WB = np.asarray(settled["settled_pelvis_T_WB"], dtype=np.float64)
    pose = {
        "position_W": T_WB[:3, 3],
        "rotation_W": T_WB[:3, :3],
        "T_WB": T_WB,
    }
    return search, patches, solver, pose, metadata


def native_fk(search, solver, q, patches, pose):
    import pinocchio as pin

    q = np.asarray(q, dtype=np.float64).reshape(-1)
    model = solver.reduced_robot.model
    data = model.createData()
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    result = {
        "q_14d": q.tolist(),
        "finite": bool(q.shape == (14,) and np.isfinite(q).all()),
    }
    positions_B = {}
    positions_W = {}
    for side, prefix in (("left", "L"), ("right", "R")):
        ee = data.oMf[model.getFrameId("{}_ee".format(prefix))]
        patch_rotation_B = ee.rotation @ np.asarray(
            patches[side]["patch_rotation_from_link"], dtype=np.float64
        )
        patch_B = ee.translation + ee.rotation @ (
            np.asarray(patches[side]["local_patch_offset_m"], dtype=np.float64)
            - EE_OFFSETS[side]
        )
        patch_W = pose["position_W"] + pose["rotation_W"] @ patch_B
        patch_rotation_W = pose["rotation_W"] @ patch_rotation_B
        positions_B[side] = patch_B
        positions_W[side] = patch_W
        result[side] = {
            "xyz_B": patch_B,
            "xyz_W": patch_W,
            "normal_W": patch_rotation_W[:, 0],
            "distal_W": patch_rotation_W[:, 2],
            "normal_error_deg": angle_deg(patch_rotation_W[:, 0], DESIRED_NORMAL),
            "distal_error_deg": angle_deg(patch_rotation_W[:, 2], DESIRED_DISTAL),
            "pelvis_front_pass": bool(patch_B[0] > 0.0),
        }
    left_B = positions_B["left"]
    right_B = positions_B["right"]
    y_values = [float(left_B[1]), float(right_B[1])]
    separation = float(np.linalg.norm(positions_W["left"] - positions_W["right"]))
    result["hand_geometry"] = {
        "separation_m": separation,
        "y_separation_m": abs(y_values[0] - y_values[1]),
        "y_midpoint_abs_m": abs(float(np.mean(y_values))),
        "within_0p70m_rear_face_width": bool(max(abs(y_values[0]), abs(y_values[1])) <= 0.35),
        "left_right_mirror_q_error_l2_rad": float(
            np.linalg.norm(q[:7] - MIRROR_SIGNS * q[7:])
        ),
    }
    limits = bool(
        result["finite"]
        and np.all(q >= model.lowerPositionLimit)
        and np.all(q <= model.upperPositionLimit)
    )
    margin = (
        float(np.min(np.minimum(q - model.lowerPositionLimit, model.upperPositionLimit - q)))
        if result["finite"]
        else None
    )
    pairs = search.collision_pairs(solver, q) if result["finite"] else []
    result["joint_limits_pass"] = limits
    result["joint_limit_margin_min_rad"] = margin
    result["self_collision"] = bool(pairs)
    result["self_collision_pairs"] = pairs
    orientation = [
        result[side]["normal_error_deg"]
        for side in ("left", "right")
    ] + [
        result[side]["distal_error_deg"]
        for side in ("left", "right")
    ]
    z_error = [
        abs(float(result[side]["xyz_W"][2]) - 0.65)
        for side in ("left", "right")
    ]
    reasons = []
    if not result["finite"]:
        reasons.append("Q_INVALID")
    if max(orientation) > 15.0:
        reasons.append("ORIENTATION_OVER_15DEG")
    if not all(result[side]["pelvis_front_pass"] for side in ("left", "right")):
        reasons.append("HANDS_NOT_IN_FRONT")
    if not all(0.58 <= float(result[side]["xyz_W"][2]) <= 0.74 for side in ("left", "right")):
        reasons.append("PALM_Z_OUTSIDE_0P58_0P74")
    if not result["hand_geometry"]["within_0p70m_rear_face_width"]:
        reasons.append("HANDS_OUTSIDE_0P70M_REAR_FACE_WIDTH")
    if not result["joint_limits_pass"]:
        reasons.append("JOINT_LIMITS")
    if result["self_collision"]:
        reasons.append("SELF_COLLISION")
    result["native_hard_pass"] = not reasons
    result["native_hard_reasons"] = reasons
    result["task_error"] = {
        "orientation_max_deg": max(orientation),
        "normal_max_deg": max(result[side]["normal_error_deg"] for side in ("left", "right")),
        "distal_max_deg": max(result[side]["distal_error_deg"] for side in ("left", "right")),
        "palm_z_max_abs_error_m": max(z_error),
        "symmetry_y_midpoint_abs_m": result["hand_geometry"]["y_midpoint_abs_m"],
        "sort_key": [
            max(orientation),
            max(z_error),
            result["hand_geometry"]["y_midpoint_abs_m"],
            result["hand_geometry"]["left_right_mirror_q_error_l2_rad"],
        ],
    }
    return result


def sample_motion(motion_path, frames_per_motion):
    try:
        import joblib
    except ModuleNotFoundError:
        joblib_site = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/lib/python3.11/site-packages")
        if not joblib_site.exists():
            raise RuntimeError("MISSING_TRAINING_MOTION_ASSET_LOADER")
        sys.path.append(str(joblib_site))
        import joblib

    data = joblib.load(motion_path)
    records = []
    seen = set()
    raw_frames = 0
    for motion_index, name in enumerate(sorted(data)):
        item = data[name]
        dof = np.asarray(item["dof"], dtype=np.float64)
        if dof.ndim != 2 or dof.shape[1] != 29:
            raise RuntimeError("MOTION_DOF_SHAPE_INVALID:{}".format(name))
        frame_indices = np.unique(
            np.linspace(0, dof.shape[0] - 1, min(frames_per_motion, dof.shape[0]), dtype=int)
        )
        for frame_index in frame_indices:
            raw_frames += 1
            q = dof[int(frame_index), 15:29]
            if q.shape != (14,) or not np.isfinite(q).all():
                continue
            dedup_key = tuple(np.round(q, 5))
            if dedup_key in seen:
                continue
            seen.add(dedup_key)
            records.append({
                "motion_index": motion_index,
                "motion_key": name,
                "frame_index": int(frame_index),
                "frame_count": int(dof.shape[0]),
                "fps": int(item.get("fps", 30)),
                "q_training_14d": q,
            })
    return data, records, raw_frames, len(seen)


def static_records(records, search, solver, patches, pose):
    evaluated = []
    for record in records:
        metrics = native_fk(search, solver, record["q_training_14d"], patches, pose)
        evaluated.append({**record, **metrics})
    return evaluated


def choose_native(evaluated):
    native = [row for row in evaluated if row["native_hard_pass"]]
    native.sort(key=lambda row: row["task_error"]["sort_key"])
    return native[:3]


def choose_near(evaluated):
    pool = [
        row for row in evaluated
        if row["finite"] and row["joint_limits_pass"] and not row["self_collision"]
    ]
    pool.sort(key=lambda row: row["task_error"]["sort_key"])
    return pool[:3]


def build_refinement_target(search, patches, pose):
    return search.make_target(0.22, 0.18, 0.65, pose, patches)


def refine_one(cp3, search, solver, training_row, target):
    import casadi

    q_training = np.asarray(training_row["q_training_14d"], dtype=np.float64)
    solver.opti.minimize(
        50.0 * solver.translational_cost
        + solver.rotation_cost
        + 0.1 * solver.smooth_cost
        + 100.0 * casadi.sumsqr(solver.var_q - casadi.DM(q_training))
    )
    q, metadata = cp3.raw_solve(
        solver,
        target["left_target_T_B"],
        target["right_target_T_B"],
        q_training,
    )
    metrics = native_fk(search, solver, q, training_row["_patches"], training_row["_pose"])
    return {
        **training_row,
        "q_refined_14d": q,
        "refinement_solver": metadata,
        "refinement_regularization": {
            "objective": "task_space_palm_plus_strong_q_minus_q_training",
            "q_training_penalty_weight": 100.0,
        },
        **metrics,
    }


def run_dynamic(args, row, index, run_root, video_root):
    from cp2b_dynamic_aware_palm_posture_recovery import inspect_dynamic

    case = "TRAINING_MANIFOLD_{:02d}_{}".format(index, row["candidate_label"]).replace(".", "p")
    q = np.asarray(row.get("q_final_14d", row["q_training_14d"]), dtype=np.float64)
    q_path = run_root / "candidate_q" / "{}.json".format(case)
    write_json(q_path, {
        "stage": "CP2B2_FALCON_TRAINING_MANIFOLD_PALM_RETRIEVAL",
        "candidate_label": row["candidate_label"],
        "motion_key": row["motion_key"],
        "frame_index": row["frame_index"],
        "q_training_14d": row["q_training_14d"],
        "q_14d": q,
        "upper_q_14d": q,
    })
    child_run = run_root / "dynamic" / case
    child_video = video_root / case
    summary_path = child_run / "{}.json".format(case)
    csv_path = child_run / "{}.csv".format(case)
    log_path = child_run / "runner.log"
    command = [
        str(args.python),
        str(REPO / "scripts" / "cp2b_matched_locomotion_ablation.py"),
        "--run-root", str(child_run),
        "--video-root", str(child_video),
        "--recovery",
        "--recovery-case", case,
        "--upper-q-json", str(q_path),
    ]
    child_run.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log_stream:
        process = subprocess.Popen(
            command,
            cwd=str(REPO),
            stdout=log_stream,
            stderr=subprocess.STDOUT,
        )
        deadline = time.monotonic() + 900.0
        artifact_complete = False
        while time.monotonic() < deadline:
            if summary_path.exists() and csv_path.exists():
                try:
                    summary = json.loads(summary_path.read_text())
                    videos = summary.get("videos", {})
                    artifact_complete = bool(videos) and all(
                        Path(item["path"]).exists() and Path(item["path"]).stat().st_size > 0
                        for item in videos.values()
                    )
                except (OSError, json.JSONDecodeError, KeyError):
                    artifact_complete = False
            if artifact_complete:
                break
            if process.poll() is not None:
                break
            time.sleep(1.0)
        if artifact_complete and process.poll() is None:
            process.terminate()
        try:
            return_code = process.wait(timeout=20.0)
        except subprocess.TimeoutExpired:
            process.kill()
            return_code = process.wait(timeout=20.0)
    if not artifact_complete or not summary_path.exists() or not csv_path.exists():
        return {
            "case": case,
            "candidate_label": row["candidate_label"],
            "status": "INVALID",
            "runner_returncode": return_code,
            "runner_log": str(log_path),
        }
    summary = json.loads(summary_path.read_text())
    summary["timeline_s"] = {
        "stand": 3.0,
        "upper_transition": 2.0,
        "walk": 4.0,
        "final_stand": 2.0,
    }
    summary["upper_posture_source"] = "training_manifold_q"
    write_json(summary_path, summary)
    result = inspect_dynamic(child_run, summary)
    result.update({
        "case": case,
        "candidate_label": row["candidate_label"],
        "motion_key": row["motion_key"],
        "frame_index": row["frame_index"],
        "runner_returncode": return_code,
        "runner_artifact_complete": True,
        "runner_run_root": str(child_run),
    })
    return result


def table_row(row):
    return {
        "candidate_label": row["candidate_label"],
        "motion_key": row["motion_key"],
        "frame_index": row["frame_index"],
        "q_training_14d": row["q_training_14d"],
        "q_refined_14d": row.get("q_refined_14d"),
        "q_final_14d": row.get("q_final_14d", row.get("q_refined_14d", row["q_training_14d"])),
        "left": row["left"],
        "right": row["right"],
        "hand_geometry": row["hand_geometry"],
        "joint_limits_pass": row["joint_limits_pass"],
        "self_collision": row["self_collision"],
        "self_collision_pairs": row["self_collision_pairs"],
        "native_hard_pass": row["native_hard_pass"],
        "native_hard_reasons": row["native_hard_reasons"],
        "task_error": row["task_error"],
        "refinement_solver": row.get("refinement_solver"),
        "refinement_regularization": row.get("refinement_regularization"),
    }


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=REPO.parent / "runs" / "cp2b2_falcon_training_manifold_palm_retrieval_{}".format(stamp))
    parser.add_argument("--video-root", type=Path, default=REPO.parent / "videos" / "cp2b2_falcon_training_manifold_palm_retrieval_{}".format(stamp))
    parser.add_argument("--frames-per-motion", type=int, default=8)
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON if DEFAULT_PYTHON.exists() else Path(sys.executable))
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    video_root = args.video_root.resolve()
    if not all(path.exists() for path in (MOTION, G1_CONFIG, SIM2REAL_CONFIG, FRAME_JSON, SETTLED_POSE_JSON, ONNX, URDF)):
        raise RuntimeError("MISSING_TRAINING_MOTION_ASSET")
    if sha256(ONNX) != ONNX_SHA256:
        raise RuntimeError("FROZEN_ONNX_SHA_MISMATCH")
    data, sampled, raw_frames, unique_frames = sample_motion(MOTION, args.frames_per_motion)
    search, patches, solver, pose, calibration_metadata = load_components()
    evaluated = static_records(
        [{**row, "_patches": patches, "_pose": pose} for row in sampled],
        search,
        solver,
        patches,
        pose,
    )
    native = choose_native(evaluated)
    for index, row in enumerate(native, start=1):
        row.setdefault("candidate_label", "NATIVE_SOURCE_{:02d}".format(index))
    refinement_started = False
    refinement_candidates = []
    final_static = native
    if not native:
        refinement_started = True
        near = choose_near(evaluated)
        cp3 = __import__("cp2a3_static_feasible_contact_pose_search")
        target = build_refinement_target(search, patches, pose)
        for row in near:
            refinement_candidates.append(refine_one(cp3, search, solver, row, target))
        for index, row in enumerate(refinement_candidates, start=1):
            row.setdefault("candidate_label", "REFINEMENT_SOURCE_{:02d}".format(index))
        final_static = [
            row for row in refinement_candidates
            if row["native_hard_pass"]
        ]
        final_static.sort(key=lambda row: row["task_error"]["sort_key"])
        final_static = final_static[:3]
    for index, row in enumerate(final_static, start=1):
        row["candidate_label"] = "CANDIDATE_{:02d}".format(index)
        row["q_final_14d"] = row.get("q_refined_14d", row["q_training_14d"])
    provenance = {
        "stage": "CP2B2_FALCON_TRAINING_MANIFOLD_PALM_RETRIEVAL",
        "motion_asset_status": "FOUND",
        "motion_asset": str(MOTION),
        "motion_asset_sha256": sha256(MOTION),
        "motion_asset_format": "joblib/pickle dictionary of 252 retargeted G1 motion clips",
        "active_config": str(G1_CONFIG),
        "sim2real_config": str(SIM2REAL_CONFIG),
        "falcon_snapshot": str(FALCON),
        "falcon_git_head": git_head(FALCON),
        "official_commit_expected": OFFICIAL_COMMIT,
        "onnx": str(ONNX),
        "onnx_sha256": sha256(ONNX),
        "training_distribution_interpretation": "active local config is ACCAD retargeted motion; AMASS is commented alternative in the same G1 motion config",
        "motion_loader": "humanoidverse.utils.motion_lib.motion_lib_base.MotionLibBase.load_data via joblib.load",
        "motion_dof_field": "clip[dof] shape [frames,29]",
        "joint_mapping": {
            "dof_order_source": "sim2real/config/g1/g1_29dof_falcon.yaml:dof_names",
            "upper_source_slice": "dof[:,15:29]",
            "upper_dof_order": list(UPPER_DOF_ORDER),
            "motor2joint": "identity",
            "joint2motor": "identity",
            "onnx_runner_mapping": "existing cp2b_matched_locomotion_ablation.py official policy mapping",
        },
        "physical_palm_frame": str(FRAME_JSON),
        "static_fk_root_pose": str(SETTLED_POSE_JSON) + "#settled_pelvis_T_WB",
        "sampling": {
            "clips": len(data),
            "frames_per_clip": args.frames_per_motion,
            "raw_sampled_frames": raw_frames,
            "deduplicated_frames": unique_frames,
            "dedup_round_digits": 5,
        },
        "calibration_metadata": calibration_metadata,
    }
    write_json(run_root / "motion_asset_provenance.json", provenance)
    write_json(run_root / "native_training_q_search.json", {
        "source": provenance,
        "sampled_records": evaluated,
        "native_candidate_count": len(native),
        "native_candidates": [table_row(row) for row in native[:3]],
        "refinement_started": refinement_started,
        "refinement_candidates": [table_row(row) for row in refinement_candidates],
        "final_static_candidates": [table_row(row) for row in final_static],
    })
    dynamic = []
    for index, row in enumerate(final_static, start=1):
        result = run_dynamic(args, row, index, run_root, video_root)
        result["candidate_label"] = row["candidate_label"]
        result["static"] = table_row(row)
        dynamic.append(result)
        if result.get("status") == "PASS":
            break
    status = "PASS" if any(item.get("status") == "PASS" for item in dynamic) else (
        "NO_NATIVE_PASS_NO_REFINED_PASS" if not native else "DYNAMIC_FAIL"
    )
    output = {
        "stage": "CP2B2_FALCON_TRAINING_MANIFOLD_PALM_RETRIEVAL",
        "run_root": str(run_root),
        "video_root": str(video_root),
        "motion_asset_provenance": provenance,
        "native_training_q_search": {
            "raw_sampled_frames": raw_frames,
            "deduplicated_frames": unique_frames,
            "native_hard_pass_count": len(native),
            "refinement_started": refinement_started,
            "refinement_candidate_count": len(refinement_candidates),
            "final_static_candidate_count": len(final_static),
        },
        "candidates": [table_row(row) for row in final_static],
        "dynamic": dynamic,
        "status": status,
        "training_started": False,
        "physical_box_used": False,
        "attach_started": False,
        "pushing_started": False,
        "old_recovery_candidates_rerun": False,
        "next_recommendation": "NO_TRAINING_NO_BOX_NO_OLD_CANDIDATE_RERUN",
    }
    write_json(run_root / "cp2b2_result.json", output)
    with (run_root / "cp2b2_table.csv").open("w", newline="") as stream:
        fields = ["candidate_label", "motion_key", "frame_index", "q_training_14d", "q_final_14d", "native_hard_pass", "normal_max_deg", "distal_max_deg", "palm_z_left_m", "palm_z_right_m", "hand_separation_m", "q_distance_to_training_l2_rad", "forward_m", "lateral_m", "yaw_rad", "max_upper_q_error_rad", "fall", "status"]
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for item in dynamic:
            static = item["static"]
            q_train = np.asarray(static["q_training_14d"], dtype=np.float64)
            q_final = np.asarray(static["q_final_14d"], dtype=np.float64)
            writer.writerow({
                "candidate_label": item["candidate_label"],
                "motion_key": static["motion_key"],
                "frame_index": static["frame_index"],
                "q_training_14d": json.dumps(static["q_training_14d"]),
                "q_final_14d": json.dumps(static["q_final_14d"]),
                "native_hard_pass": static["native_hard_pass"],
                "normal_max_deg": max(static["left"]["normal_error_deg"], static["right"]["normal_error_deg"]),
                "distal_max_deg": max(static["left"]["distal_error_deg"], static["right"]["distal_error_deg"]),
                "palm_z_left_m": static["left"]["xyz_W"][2],
                "palm_z_right_m": static["right"]["xyz_W"][2],
                "hand_separation_m": static["hand_geometry"]["separation_m"],
                "q_distance_to_training_l2_rad": float(np.linalg.norm(q_final - q_train)),
                "forward_m": item.get("forward_m"),
                "lateral_m": item.get("lateral_m"),
                "yaw_rad": item.get("yaw_rad"),
                "max_upper_q_error_rad": item.get("max_upper_q_error_rad"),
                "fall": item.get("fall"),
                "status": item.get("status"),
            })
    print("RUN_ROOT={}".format(run_root))
    print("MOTION_ASSET={}".format(MOTION))
    print("NATIVE_HARD_PASS_COUNT={}".format(len(native)))
    print("LOCAL_REFINEMENT={}".format("YES" if refinement_started else "NO"))
    print("CP2B2_STATUS={}".format(status))
    print("NEXT_RECOMMENDATION=NO_TRAINING_NO_BOX_NO_OLD_CANDIDATE_RERUN")


if __name__ == "__main__":
    raise SystemExit(main())
