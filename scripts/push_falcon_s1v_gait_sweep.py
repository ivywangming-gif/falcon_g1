#!/usr/bin/env python3
"""S1V phase 1: measure the official G1 ``v_x=0.3`` leg sweep.

This is intentionally a real single-G1 Isaac rollout, not a kinematic gait
guess.  The 5-kg task box remains in the executor only because it is part of
the verified scene construction; it is placed four metres outside the
reachable workspace and every box-contact channel is audited to be zero.
The reported envelope is formed from the frozen USD collision meshes in the
pelvis-forward frame, so it can become a conservative lower bound on the
rear-face standoff used by S1V reference discovery.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for _path in (REPO / "src", REPO / "scripts", FALCON):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

CONTROL_DT_S = 0.020
TOTAL_S = 6.0
TRANSIENT_S = 2.0
COMMAND = (0.30, 0.0, 0.0)
LEG_SAFE_MARGIN_M = 0.030
FAR_STANDOFF_M = 4.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    if isinstance(value, (bool, str)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    from falcon_g1.verified_push_executor import rotation_wxyz as _rotation

    return _rotation(np.asarray(quaternion, dtype=np.float64))


def frame_to_bgr(rgb: np.ndarray, cv2) -> np.ndarray:
    image = np.asarray(rgb)
    if image.shape[-1] == 4:
        image = image[..., :3]
    return cv2.cvtColor(image, cv2.COLOR_RGB2BGR)


def overlay(image: np.ndarray, row: dict, envelope: dict, cv2) -> np.ndarray:
    lines = (
        "S1V | verified official FALCON | no reachable task box",
        f"t={row['time_s']:.2f}s   cmd vx=+0.300   base vx={row['base_vx_b']:+.3f}",
        f"pelvis-frame KNEE/SHIN/F00T x sweep: p95={envelope['p95_m']:+.3f}  p99={envelope['p99_m']:+.3f}  max={envelope['max_m']:+.3f} m",
        f"derived rear-plane d_min=max+30mm={envelope['d_min_surface_to_pelvis_m']:.3f}m",
        f"root z={row['root_height']:.3f} roll/pitch={math.degrees(row['roll']):+.1f}/{math.degrees(row['pitch']):+.1f} deg",
        f"leg sweep samples={row['steady_samples']}  box contact={row['box_contact_force_N']:.3f} N  fall={int(row['fall'])}",
    )
    y = 28
    for line in lines:
        cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(image, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (25, 25, 25), 1, cv2.LINE_AA)
        y += 23
    # The coloured bar is deliberately a screen-space representation of the
    # pelvis-forward collision envelope, not a camera-space fake geometry.
    start_x, end_x, bar_y = 25, 350, image.shape[0] - 35
    cv2.line(image, (start_x, bar_y), (end_x, bar_y), (180, 180, 180), 1)
    scale = 1.0 / 0.55
    max_x = min(end_x, start_x + int(max(0.0, envelope['max_m']) * scale * (end_x - start_x)))
    safe_x = min(end_x, start_x + int(max(0.0, envelope['d_min_surface_to_pelvis_m']) * scale * (end_x - start_x)))
    cv2.rectangle(image, (start_x, bar_y - 9), (max_x, bar_y + 9), (0, 180, 255), -1)
    cv2.line(image, (safe_x, bar_y - 15), (safe_x, bar_y + 15), (0, 255, 0), 2)
    cv2.putText(image, "pelvis x=0", (start_x, bar_y - 18), cv2.FONT_HERSHEY_SIMPLEX, .40, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(image, "green: rear-plane lower bound", (safe_x + 5, bar_y + 28), cv2.FONT_HERSHEY_SIMPLEX, .38, (0, 255, 0), 1, cv2.LINE_AA)
    return image


def summary(values: np.ndarray) -> dict:
    values = np.asarray(values, dtype=np.float64)
    return {
        "count": int(values.size),
        "p50_m": float(np.percentile(values, 50.0)),
        "p95_m": float(np.percentile(values, 95.0)),
        "p99_m": float(np.percentile(values, 99.0)),
        "max_m": float(np.max(values)),
        "min_m": float(np.min(values)),
    }


def main() -> int:
    args = parse_args()
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    from falcon_g1.verified_push_executor import PushReset, VerifiedPushExecutor
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    import cv2

    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    executor = VerifiedPushExecutor(root, render=True, camera_views=True)
    writer = None
    result = None
    try:
        executor.construct()
        state = executor.reset(PushReset(
            upper_q_14d=np.asarray(DEFAULT_JOINT_POS[15:], dtype=np.float64),
            standoff_m=FAR_STANDOFF_M,
        ))
        body_names = tuple(executor.robot.body_names)
        pelvis_index = body_names.index("pelvis")
        root_index = pelvis_index
        shapes = cp2c.load_collision_shapes(body_names)
        selected_links = {
            "left_knee_link", "right_knee_link", "left_ankle_pitch_link", "right_ankle_pitch_link",
            "left_ankle_roll_link", "right_ankle_roll_link",
        }
        leg_shapes = [item for item in shapes if item["link_name"] in selected_links]
        if not leg_shapes:
            raise RuntimeError("S1V_GAIT_LEG_COLLIDER_MAPPING_EMPTY")
        missing_links = sorted(selected_links - {item["link_name"] for item in leg_shapes})
        if missing_links:
            raise RuntimeError("S1V_GAIT_LEG_COLLIDER_LINKS_MISSING:" + ",".join(missing_links))
        trajectory: list[dict] = []
        point_rows: list[np.ndarray] = []
        writer_path = root / "S1V_official_vx030_side.mp4"
        fps = 25.0
        for step in range(int(round(TOTAL_S / CONTROL_DT_S))):
            state = executor.step(COMMAND, np.asarray(DEFAULT_JOINT_POS[15:], dtype=np.float64))
            body_pos = np.asarray(state["body_pos_w"], dtype=np.float64)
            body_quat = np.asarray(state["body_quat_wxyz"], dtype=np.float64)
            pelvis_pos = body_pos[pelvis_index]
            pelvis_rot = rotation_wxyz(body_quat[pelvis_index])
            sample_points = {}
            all_points = []
            for shape in leg_shapes:
                rotation = rotation_wxyz(body_quat[shape["body_index"]])
                world = np.asarray(shape["local_points"], dtype=np.float64) @ rotation.T + body_pos[shape["body_index"]]
                local = (world - pelvis_pos[None, :]) @ pelvis_rot
                sample_points.setdefault(shape["link_name"], []).append(local)
                all_points.append(local)
            packed = np.concatenate(all_points, axis=0)
            if state["time_s"] >= TRANSIENT_S:
                point_rows.append(packed)
            max_force = max(float(state["left_box_contact_force"]), float(state["right_box_contact_force"]), float(state["illegal_box_contact_force"]))
            row = {
                "time_s": float(state["time_s"]), "base_vx_b": float(state["base_vx_b"]),
                "root_height": float(state["root_height"]), "roll": float(state["roll"]), "pitch": float(state["pitch"]),
                "fall": bool(state["fall"]), "box_contact_force_N": max_force,
                "joint_pos_official_29": np.asarray(state["joint_pos_official_29"], dtype=np.float64),
                "pelvis_position_world_m": pelvis_pos, "pelvis_rotation_world": pelvis_rot,
                "root_position_world_m": np.asarray(state["root_pos_w"], dtype=np.float64),
                "root_quaternion_wxyz": np.asarray(state["root_quat_wxyz"], dtype=np.float64),
                "body_position_world_m": body_pos,
                "body_quaternion_wxyz": body_quat,
                "feet_world_m": {side: body_pos[index] for side, index in state["foot_body_indices"].items()},
                "collider_centroids_pelvis_m": {name: np.concatenate(values, axis=0).mean(axis=0) for name, values in sample_points.items()},
                "collider_forward_max_pelvis_m": {name: float(np.concatenate(values, axis=0)[:, 0].max()) for name, values in sample_points.items()},
            }
            trajectory.append(row)
            if state["side_rgb"] is not None and step % 2 == 0:
                # Keep the camera co-moving with the robot so the complete six
                # second gait stays visible rather than walking out of frame.
                target = np.asarray(state["root_pos_w"], dtype=np.float32)
                target[0] += .15; target[2] = .70
                eye = target + np.asarray((0.0, 2.9, .55), dtype=np.float32)
                executor.side_camera.set_world_poses_from_view(
                    executor.torch.as_tensor(eye[None], device=executor.sim.device),
                    executor.torch.as_tensor(target[None], device=executor.sim.device),
                )
                all_steady = np.concatenate(point_rows, axis=0) if point_rows else packed
                forward = summary(all_steady[:, 0])
                envelope = {
                    **forward,
                    "d_min_surface_to_pelvis_m": float(forward["max_m"] + LEG_SAFE_MARGIN_M),
                }
                image = overlay(frame_to_bgr(state["side_rgb"], cv2), row | {"steady_samples": len(point_rows)}, envelope, cv2)
                if writer is None:
                    writer = cv2.VideoWriter(str(writer_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (image.shape[1], image.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError("S1V_GAIT_VIDEO_OPEN_FAILED")
                writer.write(image)
        if not point_rows:
            raise RuntimeError("S1V_GAIT_STEADY_WINDOW_EMPTY")
        steady_points = np.concatenate(point_rows, axis=0)
        forward = summary(steady_points[:, 0])
        by_link = {}
        for shape in leg_shapes:
            values = []
            link = shape["link_name"]
            for row in trajectory:
                if row["time_s"] >= TRANSIENT_S:
                    values.append(row["collider_forward_max_pelvis_m"][link])
            by_link[link] = summary(np.asarray(values, dtype=np.float64))
        if any(row["fall"] for row in trajectory):
            status, reasons = "FAIL", ["OFFICIAL_VX030_GAIT_FALL"]
        elif max(row["box_contact_force_N"] for row in trajectory) > .25:
            status, reasons = "FAIL", ["NO_REACHABLE_BOX_CONTACT_NONZERO"]
        elif not np.isfinite(steady_points).all():
            status, reasons = "FAIL", ["NONFINITE_COLLIDER_SWEEP"]
        else:
            status, reasons = "PASS", []
        envelope = {
            "reference_frame": "pelvis-origin, pelvis-forward +X; points transformed with the measured pelvis orientation every 20ms",
            "steady_window_s": [TRANSIENT_S, TOTAL_S],
            "collider_source": "frozen USD collision mesh vertices (knee, ankle-pitch/shin, ankle-roll/foot) rather than link origins",
            "included_links": sorted(selected_links),
            "KNEE_SHIN_FORWARD_SWEEP": forward,
            "per_link_forward_sweep": by_link,
            "LEG_SAFE_MARGIN_m": LEG_SAFE_MARGIN_M,
            "d_min_surface_to_pelvis_m": float(forward["max_m"] + LEG_SAFE_MARGIN_M),
            "definition": "rear face is at pelvis-frame +X d_min; every sampled selected leg collision vertex stays at least 30mm behind that rear plane",
        }
        np.savez_compressed(
            root / "s1v_official_vx030_gait_cycle.npz",
            time_s=np.asarray([row["time_s"] for row in trajectory], dtype=np.float64),
            joint_pos_29=np.asarray([row["joint_pos_official_29"] for row in trajectory], dtype=np.float64),
            pelvis_position_world=np.asarray([row["pelvis_position_world_m"] for row in trajectory], dtype=np.float64),
            pelvis_rotation_world=np.asarray([row["pelvis_rotation_world"] for row in trajectory], dtype=np.float64),
            root_position_world=np.asarray([row["root_position_world_m"] for row in trajectory], dtype=np.float64),
            root_quaternion_wxyz=np.asarray([row["root_quaternion_wxyz"] for row in trajectory], dtype=np.float64),
            body_position_world=np.asarray([row["body_position_world_m"] for row in trajectory], dtype=np.float64),
            body_quaternion_wxyz=np.asarray([row["body_quaternion_wxyz"] for row in trajectory], dtype=np.float64),
            body_names=np.asarray(body_names),
            leg_collider_points_pelvis=steady_points,
        )
        csv_path = root / "s1v_official_vx030_gait_timeseries.csv"
        scalar_rows = [{
            "time_s": row["time_s"], "base_vx_b": row["base_vx_b"], "root_height": row["root_height"],
            "roll_rad": row["roll"], "pitch_rad": row["pitch"], "fall": int(row["fall"]),
            "box_contact_force_N": row["box_contact_force_N"],
            **{f"{name}_forward_max_m": value for name, value in row["collider_forward_max_pelvis_m"].items()},
        } for row in trajectory]
        with csv_path.open("w", newline="") as stream:
            writer_csv = csv.DictWriter(stream, fieldnames=list(scalar_rows[0])); writer_csv.writeheader(); writer_csv.writerows(scalar_rows)
        result = {
            "stage": "S1V_OFFICIAL_VX030_GAIT_SWEPT_ENVELOPE",
            "status": status, "reasons": reasons,
            "official_action_semantics": "verified official ONNX lower target = default_lower + 0.25*lower_action; safe/default upper is held outside reachable workspace",
            "command": {"vx_mps": .30, "vy_mps": 0.0, "wz_rps": 0.0, "base_height_m": .75, "stand_command": 1.0},
            "duration_s": TOTAL_S, "transient_excluded_s": TRANSIENT_S,
            "task_box": {"in_reachable_workspace": False, "executor_standoff_m": FAR_STANDOFF_M, "max_measured_contact_force_N": max(row["box_contact_force_N"] for row in trajectory)},
            "gait_envelope": envelope,
            "time_series_csv": str(csv_path), "gait_cycle_npz": str(root / "s1v_official_vx030_gait_cycle.npz"),
            "side_video": str(writer_path), "generated_utc": datetime.now(timezone.utc).isoformat(),
        }
        write_json(root / "s1v_gait_swept_envelope.json", result)
        print("S1V_GAIT_SWEEP=" + status, flush=True)
        return 0 if status == "PASS" else 2
    except BaseException as exc:
        write_json(root / "s1v_gait_swept_envelope_failure.json", {
            "exception_type": type(exc).__name__, "exception": repr(exc), "traceback": traceback.format_exc(),
        })
        raise
    finally:
        if writer is not None:
            writer.release()
        executor.close()
        for _ in range(3):
            app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)


if __name__ == "__main__":  # pragma: no cover - Isaac entry point
    raise SystemExit(main())
