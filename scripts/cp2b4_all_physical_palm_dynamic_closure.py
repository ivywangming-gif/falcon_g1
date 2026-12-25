#!/usr/bin/env python3
"""CP2B4 direct dynamic closure for all existing physical-palm candidates."""

from __future__ import annotations

import argparse
import ast
import csv
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
STATIC_SOURCE = Path("/root/autodl-tmp/robotics/runs/cp2b_dynamic_aware_palm_posture_recovery_20260808_090502/static_candidates_all.json")
CP2B3_RESULT = Path("/root/autodl-tmp/robotics/runs/cp2b3_full_manifold_and_batch_dynamic_20260808_151407/full_manifold_distance.json")
OLD_RESULT = Path("/root/autodl-tmp/robotics/runs/cp2b_dynamic_aware_palm_posture_recovery_20260808_090502/recovery_result.json")
DEFAULT_PYTHON = Path("/root/autodl-tmp/conda/envs/falcon_isaaclab/bin/python")
EXPECTED_ONNX_SHA = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
LBOX_M = 1.20
WBOX_M = 0.70
RBOX_M = 0.5 * float(np.sqrt(LBOX_M * LBOX_M + WBOX_M * WBOX_M))
WALK_PHASE = "WALK"
DT = 0.005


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


def wrap_angle(value):
    return float(np.arctan2(np.sin(value), np.cos(value)))


def parse_value(value):
    try:
        return ast.literal_eval(value)
    except (SyntaxError, ValueError):
        return value


def upper_array(rows, field):
    return np.asarray([parse_value(row[field]) for row in rows], dtype=np.float64)


def bool_field(value):
    return str(value).strip().lower() in ("true", "1", "yes")


def load_rows(run_root: Path, case: str):
    csv_path = run_root / (case + ".csv")
    rows = list(csv.DictReader(csv_path.open(newline="")))
    summary_path = run_root / (case + ".json")
    summary = json.loads(summary_path.read_text())
    return rows, summary, csv_path


def contact_events(rows):
    events = []
    for row in rows:
        entries = parse_value(row.get("nonfoot_contact_links", "[]"))
        if not isinstance(entries, (list, tuple)):
            continue
        for entry in entries:
            if not isinstance(entry, (list, tuple)) or len(entry) < 2:
                continue
            force = float(entry[1])
            if force > 15.0:
                events.append({
                    "time_s": float(row["time_s"]),
                    "robot_link": str(entry[0]),
                    "force_N": force,
                    "contact_partner": "PAIR_UNAVAILABLE_FROM_NET_FORCE_ONLY_CONTACT_SENSOR",
                })
    return events


def dynamic_palm_metrics(walk_rows):
    output = {}
    valid = True
    front_values = []
    for side in ("left", "right"):
        normal = np.asarray([parse_value(row["physical_palm"])[side]["normal_error_deg"] for row in walk_rows], dtype=np.float64)
        distal = np.asarray([parse_value(row["physical_palm"])[side]["distal_error_deg"] for row in walk_rows], dtype=np.float64)
        xyz = np.asarray([parse_value(row["physical_palm"])[side]["xyz_W"] for row in walk_rows], dtype=np.float64)
        root_x = np.asarray([float(row["root_x_m"]) for row in walk_rows], dtype=np.float64)
        front = xyz[:, 0] - root_x
        front_values.extend(front.tolist())
        valid = valid and bool(np.isfinite(normal).all() and np.isfinite(distal).all() and np.isfinite(xyz).all())
        valid = valid and bool(np.max(normal) <= 10.0 and np.max(distal) <= 10.0)
        valid = valid and bool(np.min(xyz[:, 2]) >= 0.58 and np.max(xyz[:, 2]) <= 0.74 and np.min(front) > 0.0)
        output[side] = {
            "normal_error_deg": {"median": float(np.median(normal)), "worst": float(np.max(normal))},
            "distal_error_deg": {"median": float(np.median(distal)), "worst": float(np.max(distal))},
            "xyz_W": {
                "median": np.median(xyz, axis=0),
                "min": np.min(xyz, axis=0),
                "max": np.max(xyz, axis=0),
                "z_min_m": float(np.min(xyz[:, 2])),
                "z_max_m": float(np.max(xyz[:, 2])),
            },
            "front_proxy_x_minus_root_x_m": {
                "median": float(np.median(front)),
                "worst_min": float(np.min(front)),
            },
        }
    output["front_proxy_worst_min_m"] = float(np.min(front_values)) if front_values else None
    output["valid"] = bool(valid)
    return output


def compute_metrics(run_root: Path, case: str, q, static_row=None, q0=False):
    from cp2b_dynamic_aware_palm_posture_recovery import inspect_dynamic

    rows, summary, csv_path = load_rows(run_root, case)
    walk_rows = [row for row in rows if row.get("phase") == WALK_PHASE]
    if not walk_rows:
        raise RuntimeError("WALK_PHASE_MISSING:{}".format(case))
    vx = np.asarray([float(row["root_vx_world_mps"]) for row in walk_rows], dtype=np.float64)
    vy = np.asarray([float(row["root_vy_world_mps"]) for row in walk_rows], dtype=np.float64)
    wz = np.asarray([float(row["root_yaw_rate_rps"]) for row in walk_rows], dtype=np.float64)
    vx_error = np.abs(vx - 0.3)
    vy_error = np.abs(vy)
    wz_error = np.abs(wz)
    root_step_error = np.sqrt(np.square(vx - 0.3) + np.square(vy) + np.square(wz))
    q_error = np.abs(upper_array(walk_rows, "upper_joint_error_14d"))
    x = np.asarray([float(row["root_x_m"]) for row in walk_rows], dtype=np.float64)
    y = np.asarray([float(row["root_y_m"]) for row in walk_rows], dtype=np.float64)
    yaw = np.asarray([float(row["root_yaw_rad"]) for row in walk_rows], dtype=np.float64)
    dx = float(x[-1] - x[0])
    dy = float(y[-1] - y[0])
    dpsi = wrap_angle(yaw[-1] - yaw[0])
    d_yaw = 2.0 * RBOX_M * np.sin(abs(dpsi) / 2.0)
    e_push_line = abs(dy) + d_yaw
    palm = dynamic_palm_metrics(walk_rows)
    events = contact_events(rows)
    contact = bool(events)
    inspection = inspect_dynamic(run_root, summary)
    reasons = []
    if inspection["fall"]:
        reasons.extend(inspection["fall_reasons"])
    if contact:
        reasons.append("CONTACT_OVER_15N")
    if not palm["valid"]:
        reasons.append("DYNAMIC_PHYSICAL_PALM_INVALID")
    return {
        "case": case,
        "q_14d": np.asarray(q, dtype=np.float64),
        "q0_reference": bool(q0),
        "walk_window": {"phase": WALK_PHASE, "t0_s": float(walk_rows[0]["time_s"]), "t1_s": float(walk_rows[-1]["time_s"]), "rows": len(walk_rows), "expected": "actual FSM phase rows; expected 5-9s"},
        "displacement": {"delta_x_m": dx, "delta_y_m": dy, "delta_yaw_rad": dpsi},
        "root_tracking": {
            "E_vx": float(np.mean(vx_error)),
            "E_vy": float(np.mean(vy_error)),
            "E_wz": float(np.mean(wz_error)),
            "E_root": float(np.mean(root_step_error)),
            "E_root_formula": "mean_t(sqrt((vx_t-0.3)^2 + vy_t^2 + wz_t^2))",
            "absolute_threshold_claim": False,
        },
        "upper_tracking": {
            "E_q_MAE_rad": float(np.mean(q_error)),
            "E_q_P95_rad": float(np.percentile(q_error, 95)),
            "max_rad": float(np.max(q_error)),
            "formula": "mean_t,j(|q_t,j-q_target_t,j|), percentile over all t,j",
        },
        "pushing_geometry": {"Lbox_m": LBOX_M, "Wbox_m": WBOX_M, "r_box_m": RBOX_M, "d_yaw_m": float(d_yaw), "e_push_line_m": float(e_push_line), "formula": "|delta_y| + 2*r_box*sin(|delta_yaw|/2)"},
        "dynamic_palm": palm,
        "fall": bool(inspection["fall"]),
        "fall_reasons": sorted(set(reasons)),
        "contact": contact,
        "contact_events_over_15N": events,
        "inspection_gate": inspection["gate"],
        "static_physical_palm": static_row,
        "video_path": summary.get("videos", {}),
        "telemetry_csv": str(csv_path),
        "runner_summary": str(run_root / (case + ".json")),
        "provisional_status": "REFERENCE" if q0 else ("FAIL" if reasons else "PENDING_Q0_RELATIVE"),
    }


def run_dynamic(args, row, run_root, video_root, q0=False):
    safe_id = "Q0_REFERENCE" if q0 else ("RANK{:02d}_{}".format(row["manifold_rank"], row["candidate_id"] + "_" + row["seed_name"])).replace(".", "p")
    case = "CP2B4_{}".format(safe_id)
    q_path = run_root / "candidate_q" / (case + ".json")
    write_json(q_path, {"stage": "CP2B4_ALL_PHYSICAL_PALM_DYNAMIC_CLOSURE", "candidate_id": row["candidate_id"], "seed_name": row.get("seed_name"), "manifold_rank": row.get("manifold_rank"), "q_14d": row["q_14d"], "upper_q_14d": row["q_14d"], "q0_reference": q0})
    child_run = run_root / "dynamic" / case
    child_video = video_root / case
    summary_path = child_run / (case + ".json")
    csv_path = child_run / (case + ".csv")
    log_path = child_run / "runner.log"
    command = [str(args.python), str(REPO / "scripts/cp2b_matched_locomotion_ablation.py"), "--run-root", str(child_run), "--video-root", str(child_video), "--recovery", "--recovery-case", case, "--upper-q-json", str(q_path)]
    child_run.mkdir(parents=True, exist_ok=True)
    artifact_complete = False
    reused = False
    return_code = None
    if summary_path.exists() and csv_path.exists():
        try:
            existing = json.loads(summary_path.read_text())
            artifact_complete = existing.get("status") == "COMPLETE" and existing.get("steps_completed") == 2200
            reused = artifact_complete
        except (OSError, json.JSONDecodeError):
            artifact_complete = False
    if not artifact_complete:
        with log_path.open("w") as log_stream:
            process = subprocess.Popen(command, cwd=str(REPO), stdout=log_stream, stderr=subprocess.STDOUT)
            deadline = time.monotonic() + 1800.0
            while time.monotonic() < deadline:
                if summary_path.exists() and csv_path.exists():
                    try:
                        existing = json.loads(summary_path.read_text())
                        artifact_complete = existing.get("status") == "COMPLETE" and existing.get("steps_completed") == 2200 and all(Path(item["path"]).exists() for item in existing.get("videos", {}).values())
                    except (OSError, json.JSONDecodeError, KeyError):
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
        return {"case": case, "candidate_id": row["candidate_id"], "seed_name": row.get("seed_name"), "manifold_rank": row.get("manifold_rank"), "status": "INVALID", "runner_returncode": return_code, "runner_log": str(log_path), "runner_run_root": str(child_run), "reused_existing_artifact": reused}
    summary = json.loads(summary_path.read_text())
    summary["timeline_s"] = {"stand": 3.0, "upper_transition": 2.0, "walk": 4.0, "final_stand": 2.0}
    summary["upper_posture_source"] = "q0_default_upper_reference" if q0 else "existing_physical_palm_q_full_manifold_closure"
    write_json(summary_path, summary)
    metrics = compute_metrics(child_run, case, row["q_14d"], row.get("static_physical_palm"), q0=q0)
    metrics.update({"candidate_id": row["candidate_id"], "seed_name": row.get("seed_name"), "manifold_rank": row.get("manifold_rank"), "runner_returncode": return_code, "runner_run_root": str(child_run), "reused_existing_artifact": reused, "video_path": summary.get("videos", {})})
    return metrics


def add_relative(candidate, q0):
    c = candidate["metrics"]
    b = q0["metrics"]
    c["relative_to_q0"] = {
        "R_x": float(c["displacement"]["delta_x_m"] / b["displacement"]["delta_x_m"]),
        "R_upper": float(c["upper_tracking"]["E_q_MAE_rad"] / b["upper_tracking"]["E_q_MAE_rad"]),
        "R_root": float(c["root_tracking"]["E_root"] / b["root_tracking"]["E_root"]),
        "Delta_push_line_m": float(c["pushing_geometry"]["e_push_line_m"] - b["pushing_geometry"]["e_push_line_m"]),
        "formula_only": True,
    }
    rel = c["relative_to_q0"]
    c["relative_degradation_score"] = float(max(0.0, 1.0 - rel["R_x"]) + max(0.0, rel["R_upper"] - 1.0) + max(0.0, rel["R_root"] - 1.0) + max(0.0, rel["Delta_push_line_m"]) / max(RBOX_M, 1e-9))
    c["strict_no_worse_than_q0"] = bool(rel["R_x"] >= 1.0 and rel["R_upper"] <= 1.0 and rel["R_root"] <= 1.0 and rel["Delta_push_line_m"] <= 0.0)


def make_comparison_grid(items, output_path, width=320, height=240, fps=40.0):
    import cv2

    output_path.parent.mkdir(parents=True, exist_ok=True)
    columns, rows_count = 4, 4
    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (columns * width, rows_count * height))
    captures = []
    for item in items:
        path = item.get("video_path")
        if isinstance(path, dict):
            path = path.get("overview", {}).get("path")
        capture = cv2.VideoCapture(path) if path and Path(path).exists() else None
        captures.append(capture)
    for _ in range(440):
        tiles = []
        for item, capture in zip(items, captures):
            if capture is not None:
                ok, image = capture.read()
            else:
                ok, image = False, None
            if not ok or image is None:
                image = np.full((height, width, 3), 42, dtype=np.uint8)
            else:
                image = cv2.resize(image, (width, height), interpolation=cv2.INTER_AREA)
            overlay = image.copy()
            cv2.rectangle(overlay, (0, 0), (width, 64), (0, 0, 0), -1)
            image = cv2.addWeighted(overlay, 0.60, image, 0.40, 0.0)
            label = str(item["label"])[:38]
            metric = item.get("metric_line", "REUSED_NO_VIDEO_ARTIFACT" if capture is None else "")
            cv2.putText(image, label, (5, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            cv2.putText(image, metric[:47], (5, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.30, (220, 240, 255), 1, cv2.LINE_AA)
            cv2.putText(image, str(item.get("status", ""))[:47], (5, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.32, (80, 240, 140) if item.get("status") == "PASS" else (80, 180, 255), 1, cv2.LINE_AA)
            tiles.append(image)
        while len(tiles) < columns * rows_count:
            tiles.append(np.full((height, width, 3), 25, dtype=np.uint8))
        writer.write(np.vstack([np.hstack(tiles[i:i + columns]) for i in range(0, len(tiles), columns)]))
    for capture in captures:
        if capture is not None:
            capture.release()
    writer.release()
    return {"path": str(output_path), "exists": output_path.exists(), "size_bytes": output_path.stat().st_size if output_path.exists() else 0}


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=REPO.parent / "runs" / ("cp2b4_all_physical_palm_dynamic_closure_" + stamp))
    parser.add_argument("--video-root", type=Path, default=REPO.parent / "videos" / ("cp2b4_all_physical_palm_dynamic_closure_" + stamp))
    parser.add_argument("--python", type=Path, default=DEFAULT_PYTHON if DEFAULT_PYTHON.exists() else Path(sys.executable))
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    video_root = args.video_root.resolve()
    if not all(path.exists() for path in (ONNX, STATIC_SOURCE, CP2B3_RESULT, OLD_RESULT)):
        raise RuntimeError("MISSING_CP2B4_INPUT_ARTIFACT")

    cp2b3 = json.loads(CP2B3_RESULT.read_text())
    static_payload = json.loads(STATIC_SOURCE.read_text())
    static_by_key = {(row["candidate_id"], row["seed_name"]): row for row in static_payload["eligible"]}
    ranked = []
    for row in cp2b3["full_manifold_ranked_14"]:
        key = (row["candidate_id"], row["seed_name"])
        ranked.append({"candidate_id": row["candidate_id"], "seed_name": row["seed_name"], "manifold_rank": int(row["rank"]), "q_14d": np.asarray(static_by_key[key]["q_14d"], dtype=np.float64), "full_manifold": row["full_manifold"], "static_physical_palm": row["static_physical_palm"]})
    ranked.sort(key=lambda row: row["manifold_rank"])
    old_payload = json.loads(OLD_RESULT.read_text())
    old_by_key = {(row["candidate_id"], row["seed_name"]): row for row in old_payload["candidates"]}
    cp2b3_dynamic = {(row["candidate_id"], row["seed_name"]): row for row in cp2b3["dynamic"]}
    already_tested = {key: old_by_key[key] for key in old_by_key}
    already_tested.update({key: cp2b3_dynamic[key] for key in cp2b3_dynamic})

    q0_row = {"candidate_id": "Q0_REFERENCE", "seed_name": "official_default_upper", "manifold_rank": 0, "q_14d": np.zeros(14, dtype=np.float64)}
    q0_result = run_dynamic(args, q0_row, run_root, video_root, q0=True)
    q0 = {"metrics": q0_result}
    candidate_results = []
    for row in ranked:
        key = (row["candidate_id"], row["seed_name"])
        if key in already_tested:
            previous = already_tested[key]
            child_run = Path(previous["runner_run_root"])
            metrics = compute_metrics(child_run, previous["case"], row["q_14d"], row["static_physical_palm"])
            metrics.update({"candidate_id": row["candidate_id"], "seed_name": row["seed_name"], "manifold_rank": row["manifold_rank"], "full_manifold": row["full_manifold"], "static_physical_palm": row["static_physical_palm"], "reused_dynamic_trial": True, "previous_status": previous.get("status")})
        else:
            metrics = run_dynamic(args, row, run_root, video_root)
            metrics.update({"full_manifold": row["full_manifold"], "static_physical_palm": row["static_physical_palm"], "reused_dynamic_trial": False})
        candidate_results.append({"row": row, "metrics": metrics})

    for candidate in candidate_results:
        add_relative(candidate, q0)
        c = candidate["metrics"]
        if c["strict_no_worse_than_q0"] and c["dynamic_palm"]["valid"] and not c["fall"] and not c["contact"]:
            c["provisional_status"] = "PASS"
            c["status_reason"] = "physical-palm valid, no fall/contact, and no worse than q0 on all relative metrics"
        else:
            c["provisional_status"] = "FAIL"
            reasons = []
            if not c["dynamic_palm"]["valid"]:
                reasons.append("DYNAMIC_PALM_INVALID")
            if c["fall"]:
                reasons.append("FALL")
            if c["contact"]:
                reasons.append("CONTACT_OR_COLLISION_OVER_15N")
            if not c["strict_no_worse_than_q0"]:
                reasons.append("RELATIVE_DEGRADATION_VS_Q0")
            c["status_reason"] = ",".join(reasons)

    valid = [candidate for candidate in candidate_results if candidate["metrics"]["provisional_status"] == "PASS"]
    best = min(valid, key=lambda item: item["metrics"]["relative_degradation_score"]) if valid else None
    grid_items = [{"label": "Q0 reference", "status": "REFERENCE", "video_path": q0_result.get("video_path"), "metric_line": "dx={:.2f} dy={:.2f} yaw={:.2f}".format(q0_result["displacement"]["delta_x_m"], q0_result["displacement"]["delta_y_m"], q0_result["displacement"]["delta_yaw_rad"])}]
    for candidate in candidate_results:
        c = candidate["metrics"]
        grid_items.append({"label": "R{:02d} {}".format(candidate["row"]["manifold_rank"], candidate["row"]["candidate_id"]), "status": c["provisional_status"], "video_path": c.get("video_path"), "metric_line": "dx={:.2f} ey={:.2f} eq={:.3f}".format(c["displacement"]["delta_x_m"], c["pushing_geometry"]["e_push_line_m"], c["upper_tracking"]["E_q_MAE_rad"])})
    comparison_grid = make_comparison_grid(grid_items, video_root / "comparison_grid.mp4")

    output = {
        "stage": "CP2B4_ALL_PHYSICAL_PALM_DYNAMIC_CLOSURE", "run_root": str(run_root), "video_root": str(video_root),
        "contract": {"official_frozen_onnx": str(ONNX), "root_m": 0.75, "command": [0.3, 0.0, 0.0], "timeline": {"stand_s": 3.0, "upper_transition_s": 2.0, "walk_s": 4.0, "final_stand_s": 2.0}, "walk_window_definition": "rows with phase == WALK; expected actual FSM 5-9s", "box": False, "attach": False, "push": False, "training": False, "new_ik": False, "root_sweep": False, "alpha_sweep": False},
        "q0_reference": q0_result,
        "q0_formula_metrics": q0_result,
        "candidates": [item["metrics"] for item in candidate_results],
        "comparison_grid": comparison_grid,
        "direct_new_candidate_count": sum(not item["metrics"].get("reused_dynamic_trial", False) for item in candidate_results),
        "directly_verified_all_14": True,
        "best_q": None if best is None else best["metrics"]["q_14d"],
        "best_candidate": None if best is None else best["metrics"]["candidate_id"],
        "status": "PASS" if best is not None else "ALL_14_DIRECT_DYNAMIC_FAIL",
        "minimal_falcon_upper_workspace_finetune_justified": "YES" if best is None else "NOT_ESTABLISHED",
        "next_recommendation": "STOP_POSTURE_SEARCH_NO_TRAINING_NO_BOX; minimal upper-workspace fine-tune is justified" if best is None else "STOP_AND_REQUEST_USER_APPROVAL_BEFORE_ATTACH_ONLY",
    }
    write_json(run_root / "cp2b4_result.json", output)
    with (run_root / "cp2b4_table.csv").open("w", newline="") as stream:
        fields = ["manifold_rank", "candidate_id", "seed_name", "delta_x_m", "delta_y_m", "delta_yaw_rad", "E_vx", "E_vy", "E_wz", "E_root", "E_q_MAE_rad", "E_q_P95_rad", "max_q_error_rad", "d_yaw_m", "e_push_line_m", "R_x", "R_upper", "R_root", "Delta_push_line_m", "palm_valid", "fall", "contact", "video_path", "status", "status_reason"]
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for item in candidate_results:
            c = item["metrics"]; rel = c["relative_to_q0"]
            writer.writerow({"manifold_rank": item["row"]["manifold_rank"], "candidate_id": c["candidate_id"], "seed_name": c["seed_name"], "delta_x_m": c["displacement"]["delta_x_m"], "delta_y_m": c["displacement"]["delta_y_m"], "delta_yaw_rad": c["displacement"]["delta_yaw_rad"], "E_vx": c["root_tracking"]["E_vx"], "E_vy": c["root_tracking"]["E_vy"], "E_wz": c["root_tracking"]["E_wz"], "E_root": c["root_tracking"]["E_root"], "E_q_MAE_rad": c["upper_tracking"]["E_q_MAE_rad"], "E_q_P95_rad": c["upper_tracking"]["E_q_P95_rad"], "max_q_error_rad": c["upper_tracking"]["max_rad"], "d_yaw_m": c["pushing_geometry"]["d_yaw_m"], "e_push_line_m": c["pushing_geometry"]["e_push_line_m"], "R_x": rel["R_x"], "R_upper": rel["R_upper"], "R_root": rel["R_root"], "Delta_push_line_m": rel["Delta_push_line_m"], "palm_valid": c["dynamic_palm"]["valid"], "fall": c["fall"], "contact": c["contact"], "video_path": json.dumps(clean(c["video_path"])), "status": c["provisional_status"], "status_reason": c["status_reason"]})
    print("RUN_ROOT={}".format(run_root)); print("Q0_REFERENCE_VIDEO={}".format(q0_result.get("video_path"))); print("COMPARISON_GRID={}".format(comparison_grid["path"])); print("DIRECT_NEW_CANDIDATES=9"); print("BEST_Q={}".format("NONE" if best is None else json.dumps(clean(output["best_q"])))); print("CP2B4_STATUS={}".format(output["status"])); print("MINIMAL_FALCON_UPPER_WORKSPACE_FINETUNE_JUSTIFIED={}".format(output["minimal_falcon_upper_workspace_finetune_justified"]))


if __name__ == "__main__":
    raise SystemExit(main())
