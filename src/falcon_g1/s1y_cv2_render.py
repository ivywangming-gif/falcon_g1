"""OpenCV-only figures for S1Y geometry (the Isaac environment lacks matplotlib)."""
from __future__ import annotations

from pathlib import Path
import numpy as np


def _pixel(value: float, limits: tuple[float, float], origin: int, size: int) -> int:
    low, high = map(float, limits)
    return int(origin + (float(value) - low) * size / max(high - low, 1.0e-6))


def render_patch(path: Path, patch: dict) -> None:
    import cv2
    centers = np.asarray(patch["triangle_centers"], dtype=np.float64)
    frame = np.asarray(patch["frame"], dtype=np.float64)
    offset = np.asarray(patch["offset"], dtype=np.float64)
    local = (centers - offset[None, :]) @ frame
    image = np.full((480, 1120, 3), 248, dtype=np.uint8)
    colors = np.full((len(local), 3), (80, 80, 80), dtype=np.uint8)
    colors[np.asarray(patch["rear_ids"], dtype=np.int64)] = (81, 111, 231)
    colors[np.asarray(patch["top_ids"], dtype=np.int64)] = (143, 157, 42)
    for first, second, x0, label in ((1, 2, 30, "lateral / distal"), (0, 2, 590, "normal / distal")):
        xs, ys = local[:, first], local[:, second]
        xmin, xmax = float(xs.min()), float(xs.max())
        ymin, ymax = float(ys.min()), float(ys.max())
        padx, pady = max(.01, .08 * (xmax - xmin)), max(.01, .08 * (ymax - ymin))
        xlim, ylim = (xmin - padx, xmax + padx), (ymin - pady, ymax + pady)
        cv2.rectangle(image, (x0, 45), (x0 + 500, 445), (35, 35, 35), 1)
        for index in range(len(local)):
            cv2.circle(image, (_pixel(xs[index], xlim, x0 + 12, 476), _pixel(ys[index], ylim, 433, -376)), 2, tuple(int(v) for v in colors[index]), -1)
        cv2.putText(image, str(patch["side"]) + " " + label, (x0 + 10, 28), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(image, "orange=PALM_REAR  green=FINGER_TOP  grey=HAND_OTHER", (30, 472), cv2.FONT_HERSHEY_SIMPLEX, .48, (20, 20, 20), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError("S1Y_PATCH_PNG_WRITE_FAIL:" + str(path))


def render_static(path: Path, context, candidates: list[dict]) -> None:
    import cv2
    import pinocchio as pin
    from push_falcon_s1w_attach import compose

    rows = max(len(candidates), 1)
    image = np.full((rows * 420, 1400, 3), 250, dtype=np.uint8)
    edges = (
        ("pelvis", "left_hip_pitch_link"), ("left_hip_pitch_link", "left_knee_link"), ("left_knee_link", "left_ankle_roll_link"),
        ("pelvis", "right_hip_pitch_link"), ("right_hip_pitch_link", "right_knee_link"), ("right_knee_link", "right_ankle_roll_link"),
        ("torso_link", "left_shoulder_pitch_link"), ("left_shoulder_pitch_link", "left_elbow_link"), ("left_elbow_link", "left_wrist_yaw_link"),
        ("torso_link", "right_shoulder_pitch_link"), ("right_shoulder_pitch_link", "right_elbow_link"), ("right_elbow_link", "right_wrist_yaw_link"),
    )
    for row, candidate in enumerate(candidates):
        q = compose(context, np.asarray(candidate["q_lower_15d"]), np.asarray(candidate["q_upper_14d"]))
        data = context.model.createData()
        pin.forwardKinematics(context.model, data, q)
        pin.updateFramePlacements(context.model, data)
        root, rotation = np.asarray(candidate["root_position_world_m"]), np.asarray(candidate["root_rotation_world"])
        points = {name: root + rotation @ data.oMf[context.model.getFrameId(name)].translation for first, second in edges for name in (first, second)}
        box, rear = np.asarray(candidate["box_center_world_m"]), float(candidate["box_rear_plane_world_x"])
        for panel, axes, x0, title in ((0, (1, 2), 35, "front"), (1, (0, 2), 735, "side")):
            xlim = (box[1] - .52, box[1] + .52) if panel == 0 else (root[0] - .45, rear + 1.55)
            ylim, y0 = (-.03, 1.25), row * 420 + 45
            cv2.rectangle(image, (x0, y0), (x0 + 620, y0 + 340), (40, 40, 40), 1)
            def project(point):
                return (_pixel(point[axes[0]], xlim, x0 + 12, 596), _pixel(point[axes[1]], ylim, y0 + 328, -316))
            if panel == 0:
                corner_a, corner_b = project(np.asarray((box[0], box[1] - .35, 0.))), project(np.asarray((box[0], box[1] + .35, .80)))
            else:
                corner_a, corner_b = project(np.asarray((rear, 0., 0.))), project(np.asarray((rear + 1.40, 0., .80)))
            cv2.rectangle(image, corner_a, corner_b, (0, 80, 180), 2)
            for first, second in edges:
                cv2.line(image, project(points[first]), project(points[second]), (45, 45, 45), 2)
            for side, color in (("left", (81, 111, 231)), ("right", (143, 157, 42))):
                hand = candidate["hands"][side]
                cv2.circle(image, project(np.asarray(hand["rear_center_world_m"])), 5, color, -1)
                cv2.drawMarker(image, project(np.asarray(hand["top_center_world_m"])), color, cv2.MARKER_TRIANGLE_UP, 11, 2)
            cv2.putText(image, title, (x0 + 8, y0 + 25), cv2.FONT_HERSHEY_SIMPLEX, .55, (20, 20, 20), 1, cv2.LINE_AA)
        eta, elbows = candidate["eta"], candidate["elbow_angle_deg"]
        text = "{} d={:.3f} zpalm={:.3f} sep={:.3f} elbow={:.0f}/{:.0f} wrist={:.1f}mm".format(candidate["candidate_id"], eta["d_surface_m"], eta["z_palm_m"], eta["hand_separation_m"], elbows["left"], elbows["right"], candidate["wrist_forearm_clearance_m"] * 1000.)
        cv2.putText(image, text, (35, row * 420 + 405), cv2.FONT_HERSHEY_SIMPLEX, .50, (20, 20, 20), 1, cv2.LINE_AA)
    if not cv2.imwrite(str(path), image):
        raise RuntimeError("S1Y_STATIC_PNG_WRITE_FAIL:" + str(path))

