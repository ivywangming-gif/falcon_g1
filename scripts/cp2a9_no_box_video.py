#!/usr/bin/env python3
"""Single CP2A9 no-box video wrapper around the verified camera runner."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import sys

import numpy as np

import cp2a7_no_box_video as base
import cp2_full_wrist_posture_canary as cp2


P9_ID = "CP2A9_COMFORT_FK_FROZEN_POINT"


def create_target_visuals(stage, sim_utils, Gf, UsdGeom, candidate, patches) -> None:
    """Create target frames/balls only; deliberately no cube or plane."""
    paths = []
    for side in ("left", "right"):
        paths += [
            f"/World/CP2A2_{side}_{kind}"
            for kind in ("desired", "actual", "shoulder", "elbow", "wrist", "contact")
        ]
        paths += [
            f"/World/CP2A2_{side}_{kind}"
            for kind in ("desired_normal", "desired_finger", "actual_normal", "actual_finger", "forearm")
        ]
    for path in paths:
        if stage.GetPrimAtPath(path):
            stage.RemovePrim(path)
    for side, color in (("left", (0.95, 0.22, 0.10)), ("right", (0.10, 0.90, 0.25))):
        point = np.asarray(candidate[f"{side}_contact_world_m"], dtype=np.float64)
        desired_cfg = sim_utils.SphereCfg(radius=0.035, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=color))
        desired_cfg.func(f"/World/CP2A2_{side}_desired", desired_cfg, translation=tuple(point))
        actual_cfg = sim_utils.SphereCfg(radius=0.022, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.95, 0.10)))
        actual_cfg.func(f"/World/CP2A2_{side}_actual", actual_cfg, translation=tuple(point))
        for kind, marker_color in (
            ("shoulder", (0.95, 0.55, 0.10)), ("elbow", (0.75, 0.20, 0.90)),
            ("wrist", (0.10, 0.75, 0.95)), ("contact", color),
        ):
            marker_cfg = sim_utils.SphereCfg(radius=0.018, visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=marker_color))
            marker_cfg.func(f"/World/CP2A2_{side}_{kind}", marker_cfg, translation=tuple(point))
        desired_rotation = np.asarray(candidate[f"{side}_desired_contact_rotation_W"], dtype=np.float64)
        cp2.curve(stage, f"/World/CP2A2_{side}_desired_normal", np.vstack((point, point + desired_rotation[:, 0] * 0.12)), (1.0, 0.55, 0.05), Gf, UsdGeom)
        cp2.curve(stage, f"/World/CP2A2_{side}_desired_finger", np.vstack((point, point + desired_rotation[:, 2] * 0.12)), (0.95, 0.15, 0.85), Gf, UsdGeom)
        cp2.curve(stage, f"/World/CP2A2_{side}_actual_normal", np.vstack((point, point)), (0.90, 0.05, 0.05), Gf, UsdGeom)
        cp2.curve(stage, f"/World/CP2A2_{side}_actual_finger", np.vstack((point, point)), (0.10, 0.95, 0.15), Gf, UsdGeom)
        cp2.curve(stage, f"/World/CP2A2_{side}_forearm", np.vstack((point, point)), (0.95, 0.25, 0.75), Gf, UsdGeom)


def draw_no_box_overlay(image, row, camera_name, cv2):
    lines = [
        f"CP2A9 {P9_ID}  camera={camera_name}",
        f"phase={row['phase']}  desired FK point / actual patch",
        f"xyz err L={row.get('left_xyz_error_W')} R={row.get('right_xyz_error_W')}",
        f"position err L/R={row['left_position_error_m']:.3f}/{row['right_position_error_m']:.3f} m",
        f"palm normal err L/R={row['left_palm_normal_error_deg']:.1f}/{row['right_palm_normal_error_deg']:.1f} deg",
        f"root h/drop={row['root_height_m']:.3f}/{row['root_height_drop_m']:.3f} m vz={row['root_vertical_velocity_mps']:.2f}",
        f"torque ratio={row['torque_ratio_max']:.2f}  self={int(row['runtime_self_collision'])}",
        "NO BOX / NO CONTACT / target frames and balls only",
    ]
    overlay = image.copy()
    height = 18 * len(lines) + 12
    cv2.rectangle(overlay, (5, 5), (635, height), (0, 0, 0), -1)
    image = cv2.addWeighted(overlay, 0.62, image, 0.38, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(image, line, (12, 20 + 18 * index), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (245, 245, 245), 1, cv2.LINE_AA)
    return image


def update_outputs(run_root: Path, video_root: Path, status_path: Path, target_payload: dict) -> None:
    names = {
        "CP2A7_overview.mp4": "CP2A9_overview.mp4",
        "CP2A7_side_contact.mp4": "CP2A9_side.mp4",
        "CP2A7_overview_side.mp4": "CP2A9_overview_side.mp4",
    }
    for old, new in names.items():
        source = video_root / old
        if source.exists():
            shutil.copy2(source, video_root / new)
    raw = json.loads((run_root / "cp2a7_no_box_diagnostic.json").read_text())
    raw.update({
        "stage": "CP2A9_NO_BOX_POINT_REACH_AND_STANDOFF_DIAGNOSIS",
        "candidate_id": P9_ID,
        "physical_box_used": "NO",
        "virtual_box_used": "NO",
        "target_visuals_only": "YES",
        "d_dynamic_contact_started": "NO",
        "training_started": "NO",
        "video_overview_path": str(video_root / "CP2A9_overview.mp4"),
        "video_side_path": str(video_root / "CP2A9_side.mp4"),
        "video_composite_path": str(video_root / "CP2A9_overview_side.mp4"),
    })
    atomic = lambda p, v: p.write_text(json.dumps(v, indent=2, sort_keys=True) + "\n")
    atomic(run_root / "cp2a9_no_box_video.json", raw)
    atomic(video_root / "cp2a9_no_box_video.json", raw)
    manifest = {
        "type": "CP2A9_NO_BOX_POINT_REACH_AND_STANDOFF_DIAGNOSIS",
        "candidate_id": P9_ID, "physical_box_used": False, "virtual_box_used": False,
        "target_frames_and_balls_only": True, "training_started": False,
        "videos": {key: str(video_root / value) for key, value in {
            "overview": "CP2A9_overview.mp4", "side": "CP2A9_side.mp4",
            "overview_side_composite": "CP2A9_overview_side.mp4",
        }.items()},
        "target_payload": str(video_root / "cp2a9_video_target_payload.json"),
    }
    atomic(video_root / "cp2a9_video_manifest.json", manifest)
    status = json.loads(status_path.read_text())
    status.update({
        "STATUS": "CP2A9_NO_BOX_POINT_REACH_VIDEO_COMPLETE",
        "CP2A9_STATUS": "NO_BOX_POINT_REACH_VIDEO_COMPLETE",
        "CURRENT_STAGE": "CP2A9_NO_BOX_POINT_REACH_VIDEO_COMPLETE",
        "CANDIDATE": P9_ID,
        "BOX_CREATED": "NO", "BOX_GEOMETRY_M": None,
        "PHYSICAL_BOX_USED": "NO", "VIRTUAL_BOX_USED": "NO",
        "TARGET_VISUALS_ONLY": "YES", "DYNAMIC_CONTACT_STARTED": "NO",
        "TRAINING_STARTED": "NO", "VIDEO_ROOT": str(video_root),
        "OVERVIEW_VIDEO": str(video_root / "CP2A9_overview.mp4"),
        "SIDE_VIDEO": str(video_root / "CP2A9_side.mp4"),
        "COMPOSITE_VIDEO": str(video_root / "CP2A9_overview_side.mp4"),
    })
    atomic(status_path, status)


def main() -> int:
    if "--postprocess-only" in sys.argv:
        parser = argparse.ArgumentParser()
        parser.add_argument("--postprocess-only", action="store_true")
        parser.add_argument("--run-root", type=Path, required=True)
        parser.add_argument("--video-root", type=Path, required=True)
        parser.add_argument("--status-path", type=Path, required=True)
        parser.add_argument("--target-path", type=Path, required=True)
        parsed = parser.parse_args()
        update_outputs(
            parsed.run_root.resolve(),
            parsed.video_root.resolve(),
            parsed.status_path.resolve(),
            json.loads(parsed.target_path.read_text()),
        )
        return 0
    base.P1_ID = P9_ID
    base.cp2.create_visuals = create_target_visuals
    base.draw_p1_overlay = draw_no_box_overlay
    cp2.DEFAULT_HOLD_S = 2.0
    cp2.TRANSITION_S = 5.0
    cp2.CONTACT_HOLD_S = 4.0
    cp2.TOTAL_S = 11.0
    cp2.TOTAL_STEPS = int(round(cp2.TOTAL_S / cp2.DT))
    base.TOTAL_STEPS = cp2.TOTAL_STEPS
    result = base.main()
    if result not in (None, 0):
        return result
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    parser.add_argument("--status-path", type=Path, required=True)
    parser.add_argument("--target-path", type=Path, required=True)
    parsed, _ = parser.parse_known_args()
    update_outputs(parsed.run_root.resolve(), parsed.video_root.resolve(), parsed.status_path.resolve(), json.loads(parsed.target_path.read_text()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
