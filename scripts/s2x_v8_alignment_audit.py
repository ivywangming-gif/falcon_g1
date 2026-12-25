#!/usr/bin/env python3
"""Read-only fixed front-goal alignment semantics audit for S2X V8."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import cv2
import numpy as np

from falcon_g1.vofa_v5_contract import canonical_reward_terms

RUN = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_v8_front_goal_reproduction_20260824")


def unit(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    return v / max(n, 1e-12)


def score(robot, box, goal, sphere0):
    robot = np.asarray(robot, dtype=np.float64)
    box = np.asarray(box, dtype=np.float64)
    goal = np.asarray(goal, dtype=np.float64)
    # Sphere points move rigidly with the robot in this static perturbation.
    spheres = np.asarray(sphere0) + (robot - np.asarray([0.0, 0.0]))[None, :]
    d = np.linalg.norm(spheres[:, :2] - box[None, :2], axis=1)
    # Canonical VOFA alignment is robot->object against object->goal.  Keep
    # object->robot in the report too, since its sign is the common source of
    # the historical front/back error.
    robot_to_object = box[:2] - robot[:2]
    object_to_robot = -robot_to_object
    object_to_goal = goal[:2] - box[:2]
    c = float(np.dot(unit(robot_to_object), unit(object_to_goal)))
    angle = float(np.arccos(np.clip(c, -1.0, 1.0)))
    align = float(np.exp(-(angle ** 2) / (0.25 ** 2)))
    reach_each = np.exp(-(d ** 2) / 4.0)
    reach = float(2.0 * reach_each[0] * reach_each[1] / max(float(reach_each.sum()), 1e-12))
    terms = canonical_reward_terms(
        ee_object_distances=d,
        object_goal_vector=object_to_goal,
        # The canonical function intentionally receives robot->object.
        robot_object_vector=robot_to_object,
        lower_command=np.zeros(3), previous_lower_command=np.zeros(3),
        upper_delta=np.zeros(8), previous_upper_delta=np.zeros(8),
        object_tilt=np.zeros(2),
    )
    return {
        "robot_xy": robot[:2].tolist(), "object_to_robot": object_to_robot.tolist(),
        "robot_to_object": robot_to_object.tolist(), "object_to_goal": object_to_goal.tolist(),
        "robot_to_box_unit": unit(robot_to_object).tolist(), "box_to_goal_unit": unit(object_to_goal).tolist(),
        "dot_robot_box_box_goal": c, "normalized_angle_rad": angle,
        "alignment_raw": align, "reach_raw": reach,
        "left_distance_m": float(d[0]), "right_distance_m": float(d[1]),
        "canonical_alignment_raw": float(np.asarray(terms["alignment_raw"])),
        "canonical_total": float(np.asarray(terms["total"])),
    }


def main():
    state = json.loads((RUN / "RESET_STATE.json").read_text())
    box = np.asarray(state["box_world_xy"], dtype=np.float64)
    goal = np.asarray(state["goal_world_xy"], dtype=np.float64)
    sphere = np.asarray(state["sphere_centers_world_xyz"], dtype=np.float64)
    sphere0 = sphere[:, :2]
    cases = {
        "correct_rear": np.asarray([0.0, 0.0]),
        "lateral_plus_0p5": np.asarray([0.0, 0.5]),
        "wrong_front": np.asarray([2.6, 0.0]),
    }
    rows = []
    details = {}
    for name, robot in cases.items():
        d = score(robot, box, goal, sphere0)
        details[name] = d
        rows.append({"case": name, **d})
    with (RUN / "ALIGNMENT_LANDSCAPE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    # Metric top-down diagnostic: fixed world frame, arrows and goal zone.
    W, H = 900, 500
    img = np.full((H, W, 3), 245, np.uint8)
    xmin, xmax, ymin, ymax = -0.35, 3.45, -1.0, 1.0
    def px(x, y):
        return (int((x - xmin) / (xmax - xmin) * W), int((ymax - y) / (ymax - ymin) * H))
    cv2.circle(img, px(*goal), int(0.30 / (xmax - xmin) * W), (0, 0, 255), 3)
    cv2.putText(img, "GOAL (3.0,0.0), r=.30m", (px(*goal)[0] - 100, px(*goal)[1] - 15), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 180), 1, cv2.LINE_AA)
    cv2.rectangle(img, (px(box[0] - .7, -.35)[0], px(box[0] - .7, -.35)[1]), (px(box[0] + .7, .35)[0], px(box[0] + .7, .35)[1]), (70, 120, 190), -1)
    cv2.putText(img, "BOX (1.8,0.0)", (px(*box)[0] - 50, px(*box)[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, .55, (255,255,255), 1, cv2.LINE_AA)
    colors = {"correct_rear": (40, 160, 40), "lateral_plus_0p5": (0, 160, 220), "wrong_front": (40, 40, 220)}
    for name, robot in cases.items():
        r = px(*robot)
        cv2.circle(img, r, 8, colors[name], -1)
        cv2.arrowedLine(img, r, px(*box), colors[name], 2, tipLength=.04)
        cv2.putText(img, f"{name}: R={details[name]['canonical_alignment_raw']:.3f}", (r[0] + 8, r[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, .45, colors[name], 1, cv2.LINE_AA)
    cv2.putText(img, "VOFA front-goal alignment landscape (canonical uses robot->object)", (12, 24), cv2.FONT_HERSHEY_SIMPLEX, .58, (20,20,20), 1, cv2.LINE_AA)
    cv2.imwrite(str(RUN / "ALIGNMENT_LANDSCAPE_TOPDOWN.png"), img)
    rank = [x[0] for x in sorted(details.items(), key=lambda kv: kv[1]["canonical_alignment_raw"], reverse=True)]
    result = {
        "frame_contract": {"object_to_robot_reported": True, "object_to_goal_reported": True, "canonical_alignment_input": "robot_to_object", "robot_to_box_dot_box_to_goal_expected": "+1 on correct rear"},
        "cases": details, "alignment_rank_descending": rank,
        "required_rank": ["correct_rear", "lateral_plus_0p5", "wrong_front"],
        "pass": rank == ["correct_rear", "lateral_plus_0p5", "wrong_front"],
        "artifact": str(RUN / "ALIGNMENT_LANDSCAPE_TOPDOWN.png"),
    }
    (RUN / "ALIGNMENT_AUDIT.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
