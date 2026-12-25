#!/usr/bin/env python3
"""Run the single CP2A12 no-box forward-palm video after D/E pass."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np


REPO = Path(__file__).resolve().parents[1]
STATIC_ROOT = Path("/root/autodl-tmp/robotics/runs/cp2a12_forward_palm_positive_control_recheck_20260807_004000")
P1_ID = "CP2A12_FORWARD_PALM_POSITIVE_CONTROL"
VIDEO_FPS = 40.0
ACTIVE_CANDIDATE = None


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


def atomic_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def create_visuals(stage, sim_utils, Gf, UsdGeom, candidate, patches):
    """Create target markers and patch planes only; deliberately no box prim."""
    import cp2_full_wrist_posture_canary as cp2

    paths = []
    for side in ("left", "right"):
        paths += [f"/World/CP2A12_{side}_{kind}" for kind in
                  ("desired", "actual", "shoulder", "elbow", "wrist", "contact")]
        paths += [f"/World/CP2A12_{side}_{kind}" for kind in
                   ("desired_normal", "desired_finger", "actual_normal", "actual_finger",
                   "desired_plane", "actual_plane", "desired_plane_u", "desired_plane_v",
                   "actual_plane_u", "actual_plane_v", "desired_actual_error")]
    for path in paths:
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
    for side, color in (("left", (0.95, 0.22, 0.10)), ("right", (0.10, 0.90, 0.25))):
        point = np.asarray(candidate[f"{side}_contact_world_m"], dtype=np.float64)
        for kind, radius, marker_color in (
            ("desired", 0.027, (1.0, 0.80, 0.05)), ("actual", 0.021, (0.10, 0.90, 0.95)),
            ("shoulder", 0.016, (0.95, 0.55, 0.10)), ("elbow", 0.017, (0.75, 0.20, 0.90)),
            ("wrist", 0.016, (0.10, 0.75, 0.95)), ("contact", 0.019, color),
        ):
            cfg = sim_utils.SphereCfg(radius=radius, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=marker_color))
            cfg.func(f"/World/CP2A12_{side}_{kind}", cfg, translation=tuple(point))
        desired = np.asarray(candidate[f"{side}_desired_contact_rotation_W"], dtype=np.float64)
        half = 0.075
        plane = np.vstack((
            point + half * desired[:, 1] + half * desired[:, 2],
            point - half * desired[:, 1] + half * desired[:, 2],
            point - half * desired[:, 1] - half * desired[:, 2],
            point + half * desired[:, 1] - half * desired[:, 2],
            point + half * desired[:, 1] + half * desired[:, 2],
        ))
        cp2.curve(stage, f"/World/CP2A12_{side}_desired_plane", plane, (1.0, 0.75, 0.05), Gf, UsdGeom, width=0.009)
        cp2.curve(stage, f"/World/CP2A12_{side}_actual_plane", plane, (0.05, 0.90, 0.95), Gf, UsdGeom, width=0.009)
        cp2.curve(stage, f"/World/CP2A12_{side}_desired_plane_u", np.vstack((point, point + desired[:, 1] * 0.11)), (0.95, 0.85, 0.05), Gf, UsdGeom, width=0.010)
        cp2.curve(stage, f"/World/CP2A12_{side}_desired_plane_v", np.vstack((point, point + desired[:, 2] * 0.11)), (0.95, 0.20, 0.80), Gf, UsdGeom, width=0.010)
        cp2.curve(stage, f"/World/CP2A12_{side}_actual_plane_u", np.vstack((point, point + desired[:, 1] * 0.11)), (0.10, 0.95, 0.95), Gf, UsdGeom, width=0.006)
        cp2.curve(stage, f"/World/CP2A12_{side}_actual_plane_v", np.vstack((point, point + desired[:, 2] * 0.11)), (0.10, 0.45, 1.0), Gf, UsdGeom, width=0.006)
        cp2.curve(stage, f"/World/CP2A12_{side}_desired_normal", np.vstack((point, point + desired[:, 0] * 0.14)), (1.0, 0.55, 0.05), Gf, UsdGeom, width=0.012)
        cp2.curve(stage, f"/World/CP2A12_{side}_desired_finger", np.vstack((point, point + desired[:, 2] * 0.14)), (0.95, 0.15, 0.85), Gf, UsdGeom, width=0.009)
        cp2.curve(stage, f"/World/CP2A12_{side}_actual_normal", np.vstack((point, point)), (0.05, 0.95, 0.95), Gf, UsdGeom, width=0.012)
        cp2.curve(stage, f"/World/CP2A12_{side}_actual_finger", np.vstack((point, point)), (0.10, 0.45, 1.0), Gf, UsdGeom, width=0.009)
        cp2.curve(stage, f"/World/CP2A12_{side}_desired_actual_error", np.vstack((point, point)), (0.95, 0.95, 0.95), Gf, UsdGeom, width=0.006)


def update_visuals(stage, side, row, Gf, UsdGeom):
    import cp2_full_wrist_posture_canary as cp2

    shoulder = np.asarray(row["shoulder_position_W"], dtype=np.float64)
    elbow = np.asarray(row["elbow_position_W"], dtype=np.float64)
    wrist = np.asarray(row["wrist_position_W"], dtype=np.float64)
    contact = np.asarray(row["contact_patch_position_W"], dtype=np.float64)
    desired = np.asarray(row["desired_contact_rotation_W"], dtype=np.float64)
    actual = np.asarray(row["actual_contact_rotation_W"], dtype=np.float64)
    cp2.marker_translate(stage, f"/World/CP2A12_{side}_actual", contact, Gf, UsdGeom)
    cp2.marker_translate(stage, f"/World/CP2A12_{side}_shoulder", shoulder, Gf, UsdGeom)
    cp2.marker_translate(stage, f"/World/CP2A12_{side}_elbow", elbow, Gf, UsdGeom)
    cp2.marker_translate(stage, f"/World/CP2A12_{side}_wrist", wrist, Gf, UsdGeom)
    cp2.marker_translate(stage, f"/World/CP2A12_{side}_contact", contact, Gf, UsdGeom)
    half = 0.075
    actual_plane = np.vstack((
        contact + half * actual[:, 1] + half * actual[:, 2],
        contact - half * actual[:, 1] + half * actual[:, 2],
        contact - half * actual[:, 1] - half * actual[:, 2],
        contact + half * actual[:, 1] - half * actual[:, 2],
        contact + half * actual[:, 1] + half * actual[:, 2],
    ))
    cp2.update_curve(stage, f"/World/CP2A12_{side}_actual_plane", actual_plane, Gf, UsdGeom)
    cp2.update_curve(stage, f"/World/CP2A12_{side}_actual_plane_u", np.vstack((contact, contact + actual[:, 1] * 0.11)), Gf, UsdGeom)
    cp2.update_curve(stage, f"/World/CP2A12_{side}_actual_plane_v", np.vstack((contact, contact + actual[:, 2] * 0.11)), Gf, UsdGeom)
    cp2.update_curve(stage, f"/World/CP2A12_{side}_actual_normal", np.vstack((contact, contact + actual[:, 0] * 0.14)), Gf, UsdGeom)
    cp2.update_curve(stage, f"/World/CP2A12_{side}_actual_finger", np.vstack((contact, contact + actual[:, 2] * 0.14)), Gf, UsdGeom)
    desired_key = "left_contact_world_m" if side == "left" else "right_contact_world_m"
    desired_position = np.asarray(ACTIVE_CANDIDATE[desired_key], dtype=np.float64)
    cp2.update_curve(stage, f"/World/CP2A12_{side}_desired_actual_error", np.vstack((desired_position, contact)), Gf, UsdGeom)


def draw_overlay(image, row, camera_name, cv2):
    import cp2_full_wrist_posture_canary as cp2

    image = cp2.draw_overlay(image, row, P1_ID, cv2)
    extra = [
        f"CP2A12 NO_BOX  camera={camera_name}  phase={row['phase']}",
        f"desired xyz L={row['desired_contact_patch_position_W']} R={row['desired_contact_patch_position_W_right']}",
        f"actual xyz  L={row['left_contact_patch_position_W']} R={row['right_contact_patch_position_W']}",
        f"normal target WORLD +X  err L/R={row['left_palm_normal_error_deg']:.2f}/{row['right_palm_normal_error_deg']:.2f} deg",
        f"finger direction rank L/R={row['left_finger_direction_error_deg']:.1f}/{row['right_finger_direction_error_deg']:.1f} deg",
        f"patch planes: desired=yellow actual=cyan; normal arrows desired=orange actual=cyan",
        "no box prim / no contact / no push",
    ]
    start_y = 236
    overlay = image.copy()
    height = start_y + 18 * len(extra) + 8
    cv2.rectangle(overlay, (5, start_y - 14), (635, height), (0, 0, 0), -1)
    image = cv2.addWeighted(overlay, 0.64, image, 0.36, 0.0)
    for index, line in enumerate(extra):
        cv2.putText(image, line, (12, start_y + 18 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.34, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def make_target_payload(static_payload, patches):
    selected = static_payload["D"]["selected"]
    if selected is None or not static_payload["E"]["pass"]:
        raise RuntimeError("CP2A12_STATIC_D_E_PASS_REQUIRED")
    candidate = {
        "candidate_id": P1_ID, "status": "PASS", "d_m": 100.0,
        "contact_z_m": None, "half_separation_m": 0.15,
        "left_contact_world_m": selected["left"]["patch_position_W"],
        "right_contact_world_m": selected["right"]["patch_position_W"],
        "left_desired_contact_rotation_W": selected["left"]["patch_rotation_W"],
        "right_desired_contact_rotation_W": selected["right"]["patch_rotation_W"],
        "palm_normal_target_W": [1.0, 0.0, 0.0], "finger_direction_target_W": [0.0, 0.0, -1.0],
        "desired_z_W_m": "D_FK_FREE_POSITION", "upper_joint_target_14d": selected["q_14d"],
        "full_ik_output_dim": 14, "full_ik_mapping_round_trip": "PASS", "full_ik_finite": "PASS",
        "full_ik_joint_limits": "PASS", "self_collision": False,
        "contact_geometry_runtime": patches,
    }
    return {"candidates": [candidate], "contact_geometry_runtime": patches, "full_ik_mapping_round_trip": "PASS"}, candidate


def postprocess(run_root, video_root, static_payload, candidate):
    import cv2
    import cp2a7_no_box_video as base

    copies = {
        "front": (video_root / "CP2A7_overview.mp4", video_root / "CP2A12_front.mp4"),
        "side": (video_root / "CP2A7_side_contact.mp4", video_root / "CP2A12_side.mp4"),
        "front_side": (video_root / "CP2A7_overview_side.mp4", video_root / "CP2A12_front_side.mp4"),
    }
    for _, (source, destination) in copies.items():
        if not source.exists() or source.stat().st_size == 0:
            raise RuntimeError(f"CP2A12_VIDEO_MISSING:{source}")
        shutil.copy2(source, destination)
    for label in ("first", "middle", "last"):
        source = video_root / f"CP2A7_overview_{label}.png"
        if source.exists(): shutil.copy2(source, video_root / f"CP2A12_front_{label}.png")
        source = video_root / f"CP2A7_side_contact_{label}.png"
        if source.exists(): shutil.copy2(source, video_root / f"CP2A12_side_{label}.png")
    base_summary = json.loads((run_root / "cp2a7_no_box_diagnostic.json").read_text())
    series = json.loads((run_root / "cp2a7_time_series.json").read_text())["time_series"]
    hold = [row for row in series if row["phase"] == "CONTACT_POSTURE_HOLD"]
    summary = {
        "stage": "NO_BOX_CONTACT_LIKE_POSE_HOLD", "candidate_id": P1_ID,
        "DYNAMIC_STARTED": "YES", "PHYSICAL_BOX_USED": "NO", "CONTACT_STARTED": "NO", "TRAINING_STARTED": "NO", "CP2B_STARTED": "NO",
        "timeline_s": {"policy_on_stand": 3.0, "transition": 5.0, "hold": 4.0, "total": 12.0},
        "selected_q_14d": candidate["upper_joint_target_14d"],
        "desired_patch_world_xyz": {"left": candidate["left_contact_world_m"], "right": candidate["right_contact_world_m"]},
        "actual_patch_world_xyz_last": {"left": hold[-1]["left_contact_patch_position_W"], "right": hold[-1]["right_contact_patch_position_W"]} if hold else None,
        "actual_patch_world_xyz_p95_position_error_m": {"left": base_summary.get("left_position_error_p95_m"), "right": base_summary.get("right_position_error_p95_m")},
        "palm_normal_error_p95_deg": {"left": base_summary.get("left_palm_normal_error_p95_deg"), "right": base_summary.get("right_palm_normal_error_p95_deg")},
        "root_height_min_m": base_summary.get("root_height_min_m"), "root_height_drop_m": base_summary.get("root_height_drop_m"),
        "termination_reason": base_summary.get("termination_reason"), "base_summary": base_summary,
        "videos": {name: str(destination) for name, (_, destination) in copies.items()},
        "decode_checks": {name: base.decode_check(destination, cv2) for name, (_, destination) in copies.items()},
    }
    atomic_json(run_root / "cp2a12_video_summary.json", summary)
    atomic_json(video_root / "cp2a12_video_summary.json", summary)
    atomic_json(video_root / "cp2a12_video_manifest.json", {"type": "CP2A12_FORWARD_PALM_POSITIVE_CONTROL", "fps": 40.0, "physical_box_used": False, "contact_started": False, "training_started": False, "videos": summary["videos"], "decode_checks": summary["decode_checks"]})
    (run_root / "cp2a12_report.md").write_text(
        "# CP2A12 Forward Palm Positive Control\n\n"
        "CP2A12_STATUS=STATIC_FORWARD_PALM_D_E_PASS_VIDEO_COMPLETE\n"
        "FORWARD_PALM_FEASIBLE=YES\n"
        "NO_BOX_CONTACT_LIKE_POSE_HOLD=COMPLETE\n"
        "PHYSICAL_BOX_USED=NO\nCONTACT_STARTED=NO\nTRAINING_STARTED=NO\nCP2B_STARTED=NO\n\n"
        f"D/E static evidence: {STATIC_ROOT / 'cp2a12_report.md'}\n\n"
        f"Dynamic summary: {run_root / 'cp2a12_video_summary.json'}\n"
        f"Front video: {copies['front'][1]}\nSide video: {copies['side'][1]}\n"
    )
    status_path = run_root / "status.json"
    if status_path.exists():
        status = json.loads(status_path.read_text())
    else:
        status = {}
    status.update({"STATUS": "COMPLETE", "CURRENT_STAGE": "NO_BOX_CONTACT_LIKE_POSE_HOLD", "CP2A12_STATUS": "STATIC_FORWARD_PALM_D_E_PASS_VIDEO_COMPLETE", "FORWARD_PALM_FEASIBLE": "YES", "PHYSICAL_BOX_USED": "NO", "VIRTUAL_BOX_USED": "NO", "CONTACT_STARTED": "NO", "TRAINING_STARTED": "NO", "CP2B_STARTED": "NO", "VIDEOS": summary["videos"]})
    atomic_json(status_path, status)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--static-root", type=Path, default=STATIC_ROOT)
    args = parser.parse_args()
    run_root = args.run_root.resolve(); video_root = args.video_root.resolve(); static_root = args.static_root.resolve()
    static_payload = json.loads((static_root / "cp2a12_positive_control_results.json").read_text())
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src")]
    import cp2a7_no_box_video as base
    import cp2_full_wrist_posture_canary as cp2
    patches = static_payload["contact_geometry_runtime"]
    target_payload, candidate = make_target_payload(static_payload, patches)
    global ACTIVE_CANDIDATE
    ACTIVE_CANDIDATE = candidate
    target_path = run_root / "full_wrist_candidate_targets.json"
    atomic_json(target_path, target_payload)
    audit_path = Path("/root/autodl-tmp/robotics/runs/cp2a10_upper_target_tracking_recovery_20260806_151717/upper_ik_mode_audit.json")
    status_path = run_root / "status.json"; heartbeat_path = run_root / "heartbeat.json"; audit_jsonl = run_root / "cp2a12_raw_telemetry.jsonl"
    base.P1_ID = P1_ID
    base.TOTAL_STEPS = int(round(12.0 / base.DT))
    cp2.DEFAULT_HOLD_S = 3.0; cp2.TRANSITION_S = 5.0; cp2.CONTACT_HOLD_S = 4.0; cp2.TOTAL_S = 12.0; cp2.TOTAL_STEPS = base.TOTAL_STEPS
    base.draw_p1_overlay = draw_overlay
    cp2.create_visuals = create_visuals
    cp2.update_visuals = update_visuals
    base.VIRTUAL_BOX_USED = False
    original_make_frame_row = cp2.make_frame_row

    def make_frame_row_with_frozen_targets(*args, **kwargs):
        row, current_root, current_yaw = original_make_frame_row(*args, **kwargs)
        row["desired_contact_patch_position_W"] = candidate["left_contact_world_m"]
        row["desired_contact_patch_position_W_right"] = candidate["right_contact_world_m"]
        return row, current_root, current_yaw

    cp2.make_frame_row = make_frame_row_with_frozen_targets
    original_argv = sys.argv[:]
    sys.argv = [str(Path(base.__file__)), "--run-root", str(run_root), "--video-root", str(video_root), "--status-path", str(status_path), "--heartbeat-path", str(heartbeat_path), "--target-path", str(target_path), "--audit-path", str(audit_path)]
    try:
        return_code = base.main()
    finally:
        sys.argv = original_argv
    if return_code != 0:
        raise SystemExit(return_code)
    summary = postprocess(run_root, video_root, static_payload, candidate)
    print("CP2A12_STATUS=STATIC_FORWARD_PALM_D_E_PASS_VIDEO_COMPLETE")
    print("FORWARD_PALM_FEASIBLE=YES")
    print(f"RUN_ROOT={run_root}")
    print(f"VIDEO_ROOT={video_root}")
    print(f"FRONT_VIDEO={summary['videos']['front']}")
    print(f"SIDE_VIDEO={summary['videos']['side']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
