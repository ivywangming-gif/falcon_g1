#!/usr/bin/env python3
"""Run exactly one frozen-FALCON CP2C XB0p34 dynamic canary."""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

import cp2c_high_contact_forward_reach as cp2c

import sys
sys.path[:0] = [str(cp2c.REPO / "scripts"), str(cp2c.REPO / "src"), str(cp2c.FALCON)]


def jacobian_diagnostic(row):
    import pinocchio as pin
    import cp2b_front_reach_flipped_palm_search as search
    import cp2b_physical_palm_frame_calibration as calibration
    robot = pin.RobotWrapper.BuildFromURDF(str(cp2c.URDF), str(cp2c.URDF.parent))
    locked = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint", "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    reduced = robot.buildReducedRobot(locked, reference_configuration=np.zeros(robot.model.nq))
    reduced.model.addFrame(pin.Frame("L_ee", reduced.model.getJointId("left_wrist_yaw_joint"), 0, pin.SE3(np.eye(3), np.asarray([0.15, -0.075, 0.0])), pin.FrameType.OP_FRAME))
    reduced.model.addFrame(pin.Frame("R_ee", reduced.model.getJointId("right_wrist_yaw_joint"), 0, pin.SE3(np.eye(3), np.asarray([0.15, 0.075, 0.0])), pin.FrameType.OP_FRAME))
    model = reduced.model; data = model.createData(); q = np.asarray(row["q_14d"], dtype=np.float64)
    pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
    result = {}
    for side, prefix in (("left", "L"), ("right", "R")):
        frame_id = model.getFrameId(f"{prefix}_ee")
        J = pin.computeFrameJacobian(model, data, q, frame_id, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:3, :]
        singular = np.linalg.svd(np.asarray(J, dtype=np.float64), compute_uv=False)
        result[side] = {"frame": f"{prefix}_ee", "sigma_min_J_pos": float(singular[-1]), "sigma_max_J_pos": float(singular[0]), "condition_number": float(singular[0] / max(singular[-1], 1e-15)), "rank_deficient_numeric": bool(singular[-1] < 1e-8), "singular_values": singular}
    result["combined"] = {"sigma_min_J_pos": float(min(result[s]["sigma_min_J_pos"] for s in ("left", "right"))), "sigma_max_J_pos": float(max(result[s]["sigma_max_J_pos"] for s in ("left", "right"))), "condition_number": float(max(result[s]["condition_number"] for s in ("left", "right"))), "rank_deficient_numeric": bool(any(result[s]["rank_deficient_numeric"] for s in ("left", "right")))}
    return result


def write_palm_height(csv_path: Path, output_csv: Path, output_png: Path):
    rows = cp2c.read_csv(csv_path); walk = [row for row in rows if row.get("phase") == "WALK"]
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as stream:
        writer = csv.writer(stream); writer.writerow(["time_s", "phase", "left_palm_z_m", "right_palm_z_m", "target_z_m"])
        for row in rows:
            writer.writerow([row["time_s"], row["phase"], row["physical_palm"]["left"]["xyz_W"][2], row["physical_palm"]["right"]["xyz_W"][2], cp2c.CONTACT_Z])
    import cv2
    width, height = 980, 540; image = np.full((height, width, 3), 248, dtype=np.uint8); left, right, top, bottom = 80, 30, 45, 60
    x_min, x_max, z_min, z_max = 0.0, 11.0, 0.45, 0.90
    def project(t, z):
        return int(left + (float(t) - x_min) / (x_max - x_min) * (width - left - right)), int(top + (z_max - float(z)) / (z_max - z_min) * (height - top - bottom))
    cv2.rectangle(image, (left, top), (width - right, height - bottom), (80, 80, 80), 1)
    for z, label in ((.50, ".50"), (.60, ".60"), (.70, ".70"), (.75, ".75"), (.80, ".80"), (.90, ".90")):
        p0, p1 = project(0, z), project(11, z); cv2.line(image, p0, p1, (220, 220, 220), 1); cv2.putText(image, label, (20, p0[1] + 5), cv2.FONT_HERSHEY_SIMPLEX, .42, (70, 70, 70), 1, cv2.LINE_AA)
    for t, label in ((5.0, "walk_start"), (9.0, "walk_end")):
        p0, p1 = project(t, z_min), project(t, z_max); cv2.line(image, p0, p1, (170, 140, 45), 1); cv2.putText(image, label, (p0[0] + 4, top + 18), cv2.FONT_HERSHEY_SIMPLEX, .44, (90, 70, 20), 1, cv2.LINE_AA)
    target0, target1 = project(0, cp2c.CONTACT_Z), project(11, cp2c.CONTACT_Z); cv2.line(image, target0, target1, (20, 150, 220), 2)
    for side, color in (("left", (75, 70, 205)), ("right", (190, 105, 35))):
        points = [project(row["time_s"], row["physical_palm"][side]["xyz_W"][2]) for row in rows]
        for a, b in zip(points[:-1], points[1:]): cv2.line(image, a, b, color, 2, cv2.LINE_AA)
        cv2.putText(image, f"{side} palm z", (width - 170, 25 if side == "left" else 45), cv2.FONT_HERSHEY_SIMPLEX, .46, color, 1, cv2.LINE_AA)
    cv2.putText(image, "XB0p34 calibrated physical-palm anchor z", (left, 25), cv2.FONT_HERSHEY_SIMPLEX, .58, (25, 25, 25), 1, cv2.LINE_AA); cv2.putText(image, "time (s)", (width // 2, height - 18), cv2.FONT_HERSHEY_SIMPLEX, .48, (30, 30, 30), 1, cv2.LINE_AA); cv2.putText(image, "z (m)", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, .48, (30, 30, 30), 1, cv2.LINE_AA)
    cv2.imwrite(str(output_png), image)


def run(args):
    static_root = args.static_root.resolve(); static_payload = json.loads((static_root / "static_candidates.json").read_text())
    row = next(item for item in static_payload["candidates"] if item["candidate_id"] == "CP2C_XB0p34")
    row["q_14d"] = np.asarray(row["q_14d"], dtype=np.float64)
    run_root, video_root = args.run_root.resolve(), args.video_root.resolve(); run_root.mkdir(parents=True, exist_ok=True); video_root.mkdir(parents=True, exist_ok=True)
    if args.reuse_existing:
        existing_jacobian = json.loads((run_root / "jacobian_diagnostic.json").read_text())
        jacobian = existing_jacobian["jacobian"]
        csv_path = run_root / "dynamic" / row["candidate_id"] / f"{row['candidate_id']}.csv"
    else:
        jacobian = jacobian_diagnostic(row)
        cp2c.write_json(run_root / "jacobian_diagnostic.json", {"candidate_id": row["candidate_id"], "q_14d": row["q_14d"], "diagnostic_only": True, "jacobian": jacobian})
        csv_path = cp2c.run_child(args, row, run_root, video_root)
    q0 = cp2c.dynamic_metrics(cp2c.Q0_CSV, np.zeros(14), "Q0_REFERENCE")
    dynamic = cp2c.dynamic_metrics(csv_path, row["q_14d"], row["candidate_id"], q0=q0)
    dynamic["run_csv"] = csv_path; dynamic["overview_video"] = video_root / row["candidate_id"] / f"{row['candidate_id']}_overview.mp4"; dynamic["side_video"] = video_root / row["candidate_id"] / f"{row['candidate_id']}_side.mp4"; dynamic["front_video"] = video_root / row["candidate_id"] / f"{row['candidate_id']}_front.mp4"; dynamic["rear_video"] = video_root / row["candidate_id"] / f"{row['candidate_id']}_rear.mp4"
    dynamic["provisional_gate"] = {"no_fall": not dynamic["fall"], "no_unexpected_nonfoot_contact": not dynamic["unexpected_nonfoot_contact"], "R_x_ge_0p90": dynamic["R_x"] >= .90, "R_root_le_1p25": dynamic["R_root"] <= 1.25, "R_upper_le_2p0": dynamic["R_upper"] <= 2.0, "R_line_le_1p25": dynamic["R_line"] <= 1.25, "Ddrop_le_0p03": dynamic["palm_hold_Ddrop_m"] <= .03}
    dynamic["provisional_pass"] = bool(all(dynamic["provisional_gate"].values()))
    palm_csv = run_root / "palm_height.csv"; palm_png = run_root / "palm_height_vs_time.png"; write_palm_height(csv_path, palm_csv, palm_png)
    q0["reference_video_overview"] = cp2c.Q0_VIDEO / "CP2B4_Q0_REFERENCE_overview.mp4"; q0["reference_video_side"] = cp2c.Q0_VIDEO / "CP2B4_Q0_REFERENCE_side.mp4"
    status = "HIGH_CONTACT_FORWARD_REACH_PROMISING" if dynamic["provisional_pass"] else "HIGH_CONTACT_FORWARD_REACH_FAIL"
    result = {"stage": "CP2C_HIGH_CONTACT_FORWARD_REACH", "run_root": run_root, "video_root": video_root, "candidate": row, "jacobian": jacobian, "dynamic": dynamic, "q0_reference_newbox": q0, "palm_height_csv": palm_csv, "palm_height_png": palm_png, "robot_pose_side": run_root / "dynamic" / row["candidate_id"] / "robot_pose_side.png", "robot_pose_front": run_root / "dynamic" / row["candidate_id"] / "robot_pose_front.png", "robot_pose_rear": run_root / "dynamic" / row["candidate_id"] / "robot_pose_rear.png", "robot_pose_3d": run_root / "dynamic" / row["candidate_id"] / "robot_pose_3d.png", "walk_start_side": run_root / "dynamic" / row["candidate_id"] / "walk_start_side.png", "walk_start_front": run_root / "dynamic" / row["candidate_id"] / "walk_start_front.png", "CP2C_STATUS": status, "physical_box_used": False, "training_started": False}
    cp2c.write_json(run_root / "cp2c_xb034_result.json", result)
    print(f"RUN_ROOT={run_root}\nCP2C_STATUS={status}\nPHYSICAL_BOX_USED=NO\nTRAINING_STARTED=NO", flush=True)
    return result


def main():
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S"); parser = argparse.ArgumentParser(); parser.add_argument("--static-root", type=Path, default=cp2c.RUNS / "cp2c_high_contact_forward_reach_20260809_static"); parser.add_argument("--run-root", type=Path, default=cp2c.RUNS / f"cp2c_xb034_dynamic_{stamp}"); parser.add_argument("--video-root", type=Path, default=cp2c.VIDEOS / f"cp2c_xb034_dynamic_{stamp}"); parser.add_argument("--isaac-python", type=Path, default=cp2c.ISAACLAB_PYTHON); parser.add_argument("--dynamic-timeout-s", type=float, default=900); parser.add_argument("--reuse-existing", action="store_true"); args = parser.parse_args(); run(args); return 0


if __name__ == "__main__": raise SystemExit(main())
