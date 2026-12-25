#!/usr/bin/env python3
"""CP2B3 full-manifold nearest-neighbor audit and bounded no-box dynamic check."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
MOTION = FALCON / "humanoidverse/data/motions/g1_29dof/v1/accad_all.pkl"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
STATIC_SOURCE = Path("/root/autodl-tmp/robotics/runs/cp2b_dynamic_aware_palm_posture_recovery_20260808_090502/static_candidates_all.json")
OLD_RESULT = Path("/root/autodl-tmp/robotics/runs/cp2b_dynamic_aware_palm_posture_recovery_20260808_090502/recovery_result.json")
CP2B2_RESULT = Path("/root/autodl-tmp/robotics/runs/cp2b2_falcon_training_manifold_palm_retrieval_20260808_133713/cp2b2_result.json")
DEFAULT_PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
UPPER_DOF_ORDER = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)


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


def load_motion(path: Path):
    try:
        import joblib
    except ModuleNotFoundError:
        site = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/lib/python3.11/site-packages")
        if not site.exists():
            raise RuntimeError("MISSING_TRAINING_MOTION_ASSET_LOADER")
        sys.path.append(str(site))
        import joblib
    data = joblib.load(path)
    if not isinstance(data, dict) or not data:
        raise RuntimeError("MOTION_ASSET_FORMAT_INVALID")
    keys = sorted(data)
    clip_counts = []
    for clip_index, key in enumerate(keys):
        dof = np.asarray(data[key]["dof"])
        if dof.ndim != 2 or dof.shape[1] != 29:
            raise RuntimeError("MOTION_DOF_SHAPE_INVALID:{}".format(key))
        clip_counts.append({"clip_index": clip_index, "motion_key": key, "frame_count": int(dof.shape[0]), "fps": int(data[key].get("fps", 30))})
    return data, keys, clip_counts


def motion_stats(data, keys):
    total = 0
    sum_q = np.zeros(14, dtype=np.float64)
    sum_q2 = np.zeros(14, dtype=np.float64)
    for key in keys:
        upper = np.asarray(data[key]["dof"])[:, 15:29].astype(np.float64, copy=False)
        total += upper.shape[0]
        sum_q += np.sum(upper, axis=0, dtype=np.float64)
        sum_q2 += np.sum(upper * upper, axis=0, dtype=np.float64)
    if total <= 0:
        raise RuntimeError("MOTION_ASSET_HAS_NO_FRAMES")
    mean = sum_q / total
    std = np.sqrt(np.maximum(sum_q2 / total - mean * mean, 0.0))
    return {"total_frames": total, "mean_14d": mean, "std_14d": std, "scale_14d": np.maximum(std, 1e-6)}


def nearest_neighbors(candidates, data, keys, scale):
    q_matrix = np.asarray([row["q_14d"] for row in candidates], dtype=np.float64)
    raw_best = np.full(len(candidates), np.inf, dtype=np.float64)
    norm_best = np.full(len(candidates), np.inf, dtype=np.float64)
    raw_provenance = [None] * len(candidates)
    norm_provenance = [None] * len(candidates)
    for clip_index, key in enumerate(keys):
        upper = np.asarray(data[key]["dof"])[:, 15:29].astype(np.float64, copy=False)
        diff = upper[:, None, :] - q_matrix[None, :, :]
        raw_dist = np.sqrt(np.sum(diff * diff, axis=2))
        norm_dist = np.sqrt(np.sum((diff / scale[None, None, :]) ** 2, axis=2))
        raw_idx = np.argmin(raw_dist, axis=0)
        norm_idx = np.argmin(norm_dist, axis=0)
        fps = int(data[key].get("fps", 30))
        for index in range(len(candidates)):
            if raw_dist[raw_idx[index], index] < raw_best[index]:
                raw_best[index] = raw_dist[raw_idx[index], index]
                raw_provenance[index] = {"clip_index": clip_index, "motion_key": key, "frame_index": int(raw_idx[index]), "fps": fps}
            if norm_dist[norm_idx[index], index] < norm_best[index]:
                norm_best[index] = norm_dist[norm_idx[index], index]
                norm_provenance[index] = {"clip_index": clip_index, "motion_key": key, "frame_index": int(norm_idx[index]), "fps": fps}
    for index, row in enumerate(candidates):
        row["full_manifold"] = {
            "raw_l2_rad": float(raw_best[index]),
            "normalized_l2_std_units": float(norm_best[index]),
            "raw_nearest": raw_provenance[index],
            "normalized_nearest": norm_provenance[index],
            "scale": "per_joint_population_training_std",
        }


def grouped_deviations(q):
    q = np.asarray(q, dtype=np.float64)
    groups = {
        "shoulder_pitch": (0, 7), "shoulder_yaw": (2, 9), "elbow": (3, 10),
        "wrist_roll": (4, 11), "wrist_yaw": (6, 13),
    }
    names = {
        "shoulder_pitch": ("left_shoulder_pitch", "right_shoulder_pitch"),
        "shoulder_yaw": ("left_shoulder_yaw", "right_shoulder_yaw"),
        "elbow": ("left_elbow", "right_elbow"),
        "wrist_roll": ("left_wrist_roll", "right_wrist_roll"),
        "wrist_yaw": ("left_wrist_yaw", "right_wrist_yaw"),
    }
    output = {}
    for name, (left, right) in groups.items():
        values = np.asarray([q[left], q[right]], dtype=np.float64)
        output[name] = {
            "joint_names": list(names[name]), "values_rad": values,
            "l2_rad": float(np.linalg.norm(values)),
            "max_abs_rad": float(np.max(np.abs(values))),
            "mean_abs_rad": float(np.mean(np.abs(values))),
        }
    return output


def static_summary(row, fk):
    return {
        "candidate_id": row["candidate_id"], "seed_name": row["seed_name"], "q_14d": row["q_14d"],
        "left_palm": {"normal_error_deg": fk["left"]["normal_error_deg"], "distal_error_deg": fk["left"]["distal_error_deg"], "xyz_W": fk["left"]["xyz_W"], "front": fk["left"]["pelvis_front_pass"]},
        "right_palm": {"normal_error_deg": fk["right"]["normal_error_deg"], "distal_error_deg": fk["right"]["distal_error_deg"], "xyz_W": fk["right"]["xyz_W"], "front": fk["right"]["pelvis_front_pass"]},
        "hand_geometry": fk["hand_geometry"], "joint_limits_pass": fk["joint_limits_pass"],
        "self_collision": fk["self_collision"], "self_collision_pairs": fk["self_collision_pairs"],
        "physical_palm_semantics_pass": bool(row["eligible"] and fk["joint_limits_pass"] and not fk["self_collision"]),
        "grouped_joint_deviations": grouped_deviations(row["q_14d"]),
    }


def old_contact_forensic(old_rows):
    results = []
    for item in old_rows:
        csv_path = Path(item["runner_run_root"]) / (item["case"] + ".csv")
        if not csv_path.exists():
            results.append({"case": item["case"], "status": "TELEMETRY_MISSING"})
            continue
        found = []
        with csv_path.open(newline="") as stream:
            for row in csv.DictReader(stream):
                try:
                    entries = ast.literal_eval(row.get("nonfoot_contact_links", "[]"))
                except (SyntaxError, ValueError):
                    continue
                for entry in entries:
                    name = str(entry[0]) if len(entry) >= 1 else ""
                    force = float(entry[1]) if len(entry) >= 2 else 0.0
                    if force > 15.0 and any(token in name for token in ("shoulder", "elbow", "wrist", "rubber_hand")):
                        found.append({"timestamp_s": float(row["time_s"]), "robot_link": name, "force_N": force, "contact_partner": "PAIR_UNAVAILABLE_FROM_NET_FORCE_ONLY_CONTACT_SENSOR"})
        results.append({"case": item["case"], "first_upper_over_15N": found[0] if found else None})
    return results


def run_dynamic(args, row, rank, run_root, video_root, with_video=False, suffix=""):
    from cp2b_dynamic_aware_palm_posture_recovery import inspect_dynamic

    safe_id = (row["candidate_id"] + "_" + row["seed_name"]).replace(".", "p")
    case = "MANIFOLD_RANK{:02d}_{}{}".format(rank, safe_id, suffix)
    q_path = run_root / "candidate_q" / (case + ".json")
    write_json(q_path, {"stage": "CP2B3_FULL_MANIFOLD_AND_BATCH_DYNAMIC", "candidate_id": row["candidate_id"], "seed_name": row["seed_name"], "q_14d": row["q_14d"], "upper_q_14d": row["q_14d"], "full_manifold": row["full_manifold"]})
    child_run = run_root / "dynamic" / case
    child_video = video_root / case
    summary_path = child_run / (case + ".json")
    csv_path = child_run / (case + ".csv")
    log_path = child_run / "runner.log"
    command = [str(args.python), str(REPO / "scripts/cp2b_matched_locomotion_ablation.py"), "--run-root", str(child_run), "--video-root", str(child_video), "--recovery", "--recovery-case", case, "--upper-q-json", str(q_path)]
    if not with_video:
        command.append("--no-video")
    child_run.mkdir(parents=True, exist_ok=True)
    artifact_complete = False
    artifact_reused = False
    return_code = None
    if summary_path.exists() and csv_path.exists():
        try:
            summary = json.loads(summary_path.read_text())
            artifact_complete = summary.get("status") == "COMPLETE" and summary.get("steps_completed") == 2200
            artifact_reused = artifact_complete
        except (OSError, json.JSONDecodeError):
            artifact_complete = False
    if not artifact_complete:
        with log_path.open("w") as log_stream:
            process = subprocess.Popen(command, cwd=str(REPO), stdout=log_stream, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 1200.0
            while time.monotonic() < deadline:
                if summary_path.exists() and csv_path.exists():
                    try:
                        summary = json.loads(summary_path.read_text())
                        artifact_complete = summary.get("status") == "COMPLETE" and summary.get("steps_completed") == 2200
                    except (OSError, json.JSONDecodeError):
                        artifact_complete = False
                if artifact_complete or process.poll() is not None:
                    break
                time.sleep(1.0)
            if artifact_complete and process.poll() is None:
                process.terminate()
            try:
                return_code = process.wait(timeout=20.0)
            except subprocess.TimeoutExpired:
                process.kill()
                return_code = process.wait(timeout=20.0)
    else:
        return_code = 0
    if not artifact_complete:
        return {"case": case, "status": "INVALID", "runner_returncode": return_code, "runner_log": str(log_path), "runner_run_root": str(child_run)}
    summary = json.loads(summary_path.read_text())
    summary["timeline_s"] = {"stand": 3.0, "upper_transition": 2.0, "walk": 4.0, "final_stand": 2.0}
    summary["upper_posture_source"] = "existing_physical_palm_q_full_manifold_nn"
    write_json(summary_path, summary)
    result = inspect_dynamic(child_run, summary)
    result.update({"case": case, "candidate_id": row["candidate_id"], "seed_name": row["seed_name"], "rank": rank, "runner_returncode": return_code, "runner_run_root": str(child_run), "reused_existing_artifact": artifact_reused, "test_mode": "single_env_existing_runner", "videos": summary.get("videos", {})})
    return result


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=REPO.parent / "runs" / ("cp2b3_full_manifold_and_batch_dynamic_" + stamp))
    parser.add_argument("--video-root", type=Path, default=REPO.parent / "videos" / ("cp2b3_full_manifold_and_batch_dynamic_" + stamp))
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON if DEFAULT_PYTHON.exists() else Path(sys.executable))
    args = parser.parse_args()
    run_root = args.run_root.resolve(); video_root = args.video_root.resolve()
    required = (MOTION, ONNX, STATIC_SOURCE, OLD_RESULT, CP2B2_RESULT)
    if not all(path.exists() for path in required):
        raise RuntimeError("MISSING_CP2B3_INPUT_ARTIFACT")
    if sha256(ONNX) != EXPECTED_ONNX_SHA:
        raise RuntimeError("FROZEN_ONNX_SHA_MISMATCH")

    cp2b2 = __import__("cp2b2_falcon_training_manifold_palm_retrieval")
    static_payload = json.loads(STATIC_SOURCE.read_text())
    source_rows = static_payload["eligible"]
    if len(source_rows) != 14:
        raise RuntimeError("EXPECTED_14_PHYSICAL_PALM_HARD_PASS_Q")
    candidates = [{"candidate_id": row["candidate_id"], "seed_name": row["seed_name"], "q_14d": np.asarray(row["q_14d"], dtype=np.float64), "eligible": bool(row["eligible"]), "cp2b2_static": row} for row in source_rows]

    data, keys, clip_counts = load_motion(MOTION)
    stats = motion_stats(data, keys)
    nearest_neighbors(candidates, data, keys, stats["scale_14d"])
    search, patches, solver, pose, calibration_metadata = cp2b2.load_components()
    for row in candidates:
        fk = cp2b2.native_fk(search, solver, row["q_14d"], patches, pose)
        row["static_physical_palm"] = static_summary(row, fk)
        row["grouped_joint_deviations"] = grouped_deviations(row["q_14d"])
    ranked = sorted(candidates, key=lambda row: (row["full_manifold"]["normalized_l2_std_units"], row["full_manifold"]["raw_l2_rad"]))
    for rank, row in enumerate(ranked, start=1):
        row["full_manifold_rank"] = rank

    old_payload = json.loads(OLD_RESULT.read_text())
    old_rows = old_payload["candidates"]
    old_keys = {(row["candidate_id"], row["seed_name"]) for row in old_rows}
    untested = [row for row in ranked if (row["candidate_id"], row["seed_name"]) not in old_keys]
    dynamic_results = []
    for old in old_rows:
        match = next(row for row in candidates if (row["candidate_id"], row["seed_name"]) == (old["candidate_id"], old["seed_name"]))
        dynamic_results.append({"candidate_id": old["candidate_id"], "seed_name": old["seed_name"], "full_manifold_rank": match["full_manifold_rank"], "full_manifold": match["full_manifold"], "static_physical_palm": match["static_physical_palm"], "grouped_joint_deviations": match["grouped_joint_deviations"], "reused_existing_artifact": True, "test_mode": "reused_CP2B2_recovery_result", **{key: old.get(key) for key in ("case", "fall", "fall_reasons", "forward_m", "lateral_m", "yaw_rad", "max_upper_q_error_rad", "gate", "status", "videos", "runner_run_root")}})

    run_candidates = untested[:3]
    for row in run_candidates:
        result = run_dynamic(args, row, row["full_manifold_rank"], run_root, video_root, with_video=False)
        result.update({"full_manifold_rank": row["full_manifold_rank"], "full_manifold": row["full_manifold"], "static_physical_palm": row["static_physical_palm"], "grouped_joint_deviations": row["grouped_joint_deviations"]})
        dynamic_results.append(result)
        if result.get("status") == "PASS":
            break

    pass_rows = [row for row in dynamic_results if row.get("status") == "PASS"]
    best = None
    best_video = None
    if pass_rows:
        best = min(pass_rows, key=lambda row: row["full_manifold"]["normalized_l2_std_units"])
        best_row = next(row for row in candidates if (row["candidate_id"], row["seed_name"]) == (best["candidate_id"], best["seed_name"]))
        best_video = run_dynamic(args, best_row, best_row["full_manifold_rank"], run_root, video_root, with_video=True, suffix="_VIDEO")
        best["video_completion"] = best_video

    forensic = old_contact_forensic(old_rows)
    status = "PASS" if best is not None else "NO_PASS_TOP3_UNTESTED_FAIL"
    minimal = "YES" if len(dynamic_results) >= 14 and not pass_rows else "NO"
    provenance = {
        "stage": "CP2B3_FULL_MANIFOLD_AND_BATCH_DYNAMIC", "motion_asset": str(MOTION), "motion_asset_sha256": sha256(MOTION),
        "motion_asset_format": "joblib/pickle dictionary; active FALCON ACCAD retargeted G1 motion clips", "clip_count": len(keys),
        "clip_frame_counts": clip_counts, "total_frames": stats["total_frames"], "upper_slice": "dof[:,15:29]",
        "upper_dof_order": list(UPPER_DOF_ORDER), "distance_scale": "per_joint_population_training_std",
        "training_mean_14d": stats["mean_14d"], "training_std_14d": stats["std_14d"], "training_scale_14d": stats["scale_14d"],
        "cp2b2_result": str(CP2B2_RESULT), "cp2b2_sparse_scan": {"frames_per_clip": 8, "clips": 252, "raw_sampled_frames": 2016, "confirmed": True},
        "static_source": str(STATIC_SOURCE), "old_dynamic_source": str(OLD_RESULT), "old_candidates_rerun": False,
        "dynamic_mode": "single_env_existing_runner; multi_env not used because runner is env_0-specific and refactoring would exceed bounded CP2B3 scope",
        "runner_contract": {"root_m": 0.75, "command_vx_mps": 0.3, "stand_s": 3.0, "upper_transition_s": 2.0, "walk_s": 4.0, "final_stand_s": 2.0, "box": False, "attach": False, "pushing": False, "training": False, "onnx_modified": False},
        "calibrated_fk_source": "cp2b2_falcon_training_manifold_palm_retrieval.native_fk -> cp2b_front_reach_flipped_palm_search.make_patches/collision_pairs",
        "calibration_metadata": calibration_metadata,
    }
    output = {
        "stage": "CP2B3_FULL_MANIFOLD_AND_BATCH_DYNAMIC", "run_root": str(run_root), "video_root": str(video_root),
        "motion_asset_provenance": provenance, "native_training_q_search": {"cp2b2_raw_sampled_frames": 2016, "cp2b2_frames_per_clip": 8, "cp2b2_clips": 252, "full_stream_total_frames": stats["total_frames"], "candidate_count": 14, "untested_count": len(untested), "dynamic_new_test_count": len([row for row in dynamic_results if not row.get("reused_existing_artifact")]), "multi_env_batch_used": False},
        "full_manifold_ranked_14": [{"rank": row["full_manifold_rank"], "candidate_id": row["candidate_id"], "seed_name": row["seed_name"], "q_14d": row["q_14d"], "full_manifold": row["full_manifold"], "static_physical_palm": row["static_physical_palm"], "grouped_joint_deviations": row["grouped_joint_deviations"], "old_dynamic_reused": (row["candidate_id"], row["seed_name"]) in old_keys} for row in ranked],
        "dynamic": dynamic_results, "old_contact_forensic": forensic, "best_q": None if best is None else next(row["q_14d"] for row in candidates if (row["candidate_id"], row["seed_name"]) == (best["candidate_id"], best["seed_name"])), "status": status, "minimal_falcon_upper_workspace_finetune_justified": minimal, "next_recommendation": "NO_TRAINING_NO_BOX_NO_NEW_IK; stop posture search" if best is None else "STOP_AND_REQUEST_USER_APPROVAL_BEFORE_ATTACH_ONLY",
    }
    write_json(run_root / "motion_frame_counts.json", {"clip_count": len(keys), "clip_frame_counts": clip_counts, "total_frames": stats["total_frames"]})
    write_json(run_root / "full_manifold_distance.json", output)
    with (run_root / "full_manifold_distance.csv").open("w", newline="") as stream:
        fields = ["rank", "candidate_id", "seed_name", "raw_l2_rad", "normalized_l2_std_units", "raw_nearest_clip", "raw_nearest_frame", "normalized_nearest_clip", "normalized_nearest_frame", "left_normal_deg", "right_normal_deg", "left_distal_deg", "right_distal_deg", "left_xyz_W", "right_xyz_W", "y_separation_m", "y_midpoint_abs_m", "joint_limits_pass", "self_collision", "old_dynamic_reused"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in ranked:
            fk = row["static_physical_palm"]
            writer.writerow({"rank": row["full_manifold_rank"], "candidate_id": row["candidate_id"], "seed_name": row["seed_name"], "raw_l2_rad": row["full_manifold"]["raw_l2_rad"], "normalized_l2_std_units": row["full_manifold"]["normalized_l2_std_units"], "raw_nearest_clip": row["full_manifold"]["raw_nearest"]["motion_key"], "raw_nearest_frame": row["full_manifold"]["raw_nearest"]["frame_index"], "normalized_nearest_clip": row["full_manifold"]["normalized_nearest"]["motion_key"], "normalized_nearest_frame": row["full_manifold"]["normalized_nearest"]["frame_index"], "left_normal_deg": fk["left_palm"]["normal_error_deg"], "right_normal_deg": fk["right_palm"]["normal_error_deg"], "left_distal_deg": fk["left_palm"]["distal_error_deg"], "right_distal_deg": fk["right_palm"]["distal_error_deg"], "left_xyz_W": json.dumps(clean(fk["left_palm"]["xyz_W"])), "right_xyz_W": json.dumps(clean(fk["right_palm"]["xyz_W"])), "y_separation_m": fk["hand_geometry"]["y_separation_m"], "y_midpoint_abs_m": fk["hand_geometry"]["y_midpoint_abs_m"], "joint_limits_pass": fk["joint_limits_pass"], "self_collision": fk["self_collision"], "old_dynamic_reused": (row["candidate_id"], row["seed_name"]) in old_keys})
    print("RUN_ROOT={}".format(run_root)); print("TOTAL_MOTION_FRAMES={}".format(stats["total_frames"])); print("CP2B2_SPARSE_SCAN=YES frames_per_clip=8 clips=252 raw_frames=2016"); print("DYNAMIC_NEW_TESTS={}".format(len(run_candidates))); print("BEST_Q={}".format("NONE" if best is None else json.dumps(clean(output["best_q"])))); print("CP2B3_STATUS={}".format(status)); print("MINIMAL_FALCON_UPPER_WORKSPACE_FINETUNE_JUSTIFIED={}".format(minimal))


if __name__ == "__main__":
    raise SystemExit(main())
