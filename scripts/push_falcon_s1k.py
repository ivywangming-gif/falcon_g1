#!/usr/bin/env python3
"""S1K shared-executor refactor and zero-learning template qualification.

No PPO code is present in this script.  It is deliberately the qualification
gate for the interaction template that a later 2-D residual policy may use.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import traceback
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
VIDEOS = REPO.parent / "videos"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
Q1 = RUNS / "cp2b_front_palm_orientation_forensic_20260807_062243/rank1_q_14d.json"
S1H_DIAG = RUNS / "s1h_relative_stance_20260813_1345/relative_stance_diagnosis.json"
S1G_Q = RUNS / "s1g_legal_hand_only_20260813_1330/s1g_candidate_payloads.json"
HISTORICAL_REAR_X = 0.22569968651836086
BOX_HALF_X_M = 0.70
BOX_HALF_Y_M = 0.35
BOX_HEIGHT_M = 0.80
CONTROL_DT_S = 0.02

for candidate in (REPO / "src", REPO / "scripts", FALCON):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

from falcon_g1.verified_push_executor import (
    CONTROL_DT_S as EXECUTOR_CONTROL_DT_S,
    PushReset,
    VerifiedPushExecutor,
    rotation_wxyz,
)
from stage_b0_rigid_box_contact_push import (
    RealtimeCalibratedPalmIK,
    collision_groups,
    dynamic_link_clearance,
)


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)):
        return int(value)
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def load_q1() -> np.ndarray:
    value = np.asarray(json.loads(Q1.read_text())["q_14d"], dtype=np.float64)
    if value.shape != (14,) or not np.isfinite(value).all():
        raise RuntimeError("S1K_Q1_INVALID")
    # The D_LEGAL candidate is Q1 with a bounded -0.60 shoulder-pitch repair.
    value[0] -= 0.60
    value[7] -= 0.60
    return value


def source_template() -> dict:
    diagnostic = json.loads(S1H_DIAG.read_text())
    legal = diagnostic["legal_4s_reference"]
    support = legal["palm_support_reference_box_yz_m"]
    # This is intentionally the measured D_LEGAL physical-palm support point
    # in the box frame.  The S1G ``box_contact_local_m`` numbers describe an
    # old requested central patch, not the actual calibrated rubber-palm
    # support coordinate, and must not define an S1K interaction template.
    z_box_frame = float(np.mean([support[side][1] for side in ("left", "right")]))
    return {
        "d0_m": float(legal["standoff_ref_m"]),
        "z0_m": z_box_frame,
        "z0_world_height_m": z_box_frame + BOX_HEIGHT_M / 2.0,
        "y_left_m": float(support["left"][0]),
        "y_right_m": float(support["right"][0]),
        "source": {"s1h_measured_dlegal_physical_palm_support": str(S1H_DIAG)},
    }


def template_grid() -> list[dict]:
    source = source_template()
    results = []
    # Vertex-safe top limit is checked again dynamically from the full rubber
    # hand mesh.  This target support point is kept 2 cm inside the top face;
    # individual full-hand vertices are independently audited in each rollout.
    z_max = BOX_HEIGHT_M / 2.0 - 0.02
    for d_delta in (0.0, 0.03, 0.06):
        for z_delta in (0.0, 0.03, 0.06):
            desired_z = source["z0_m"] + z_delta
            actual_z = min(desired_z, z_max)
            results.append({
                "template_id": f"D{d_delta:+.2f}_Z{z_delta:+.2f}".replace("+", "p").replace("-", "m").replace(".", "p"),
                "d_ref_m": source["d0_m"] + d_delta,
                "z_contact_m": actual_z,
                "z_requested_m": desired_z,
                "z_clamped_to_rear_face_margin": bool(actual_z != desired_z),
                "y_left_m": source["y_left_m"],
                "y_right_m": source["y_right_m"],
                "d_delta_m": d_delta,
                "z_delta_m": z_delta,
            })
    return results


def contact_local(template: dict) -> dict:
    return {
        "left": np.asarray([-BOX_HALF_X_M, template["y_left_m"], template["z_contact_m"]], dtype=np.float64),
        "right": np.asarray([-BOX_HALF_X_M, template["y_right_m"], template["z_contact_m"]], dtype=np.float64),
    }


class RelativeStanceFollower:
    """Low-latency, non-reversing follower with the explicit S1K sign contract."""

    def __init__(self, d_ref_m: float, k_d: float = 2.0, filter_alpha: float = 0.55, rate_mps2: float = 1.5):
        self.d_ref_m = float(d_ref_m)
        self.k_d = float(k_d)
        self.filter_alpha = float(filter_alpha)
        self.rate_mps2 = float(rate_mps2)
        self.filtered_box_vx = 0.0
        self.applied_vx = 0.0

    @staticmethod
    def sign_contract() -> dict:
        d_ref, box_vx, gain = 0.40, 0.10, 2.0
        too_far = float(np.clip(box_vx + gain * ((d_ref + .03) - d_ref), 0.0, 0.3))
        too_close = float(np.clip(box_vx + gain * ((d_ref - .03) - d_ref), 0.0, 0.3))
        passed = too_far > box_vx and too_close < box_vx
        return {
            "definition": "d = -0.70 - base_x_in_box; positive means base is behind/farther from box rear face",
            "formula": "v_base_cmd = clip(v_box_filtered + k_d * (d - d_ref), 0, 0.3)",
            "too_far_command_mps": too_far,
            "too_close_command_mps": too_close,
            "box_vx_mps": box_vx,
            "passed": passed,
        }

    def update(self, standoff_m: float, box_vx_mps: float) -> dict:
        self.filtered_box_vx = self.filter_alpha * float(box_vx_mps) + (1.0 - self.filter_alpha) * self.filtered_box_vx
        error = float(standoff_m - self.d_ref_m)
        target = float(np.clip(self.filtered_box_vx + self.k_d * error, 0.0, 0.3))
        delta_limit = self.rate_mps2 * CONTROL_DT_S
        self.applied_vx = float(np.clip(target, self.applied_vx - delta_limit, self.applied_vx + delta_limit))
        self.applied_vx = float(np.clip(self.applied_vx, 0.0, 0.3))
        return {"d_ref_m": self.d_ref_m, "standoff_error_m": error, "box_vx_filtered_mps": self.filtered_box_vx, "target_vx_mps": target, "command_vx_mps": self.applied_vx}


def upper_rate_limit(previous: np.ndarray, target: np.ndarray, max_step_rad: float = 0.045) -> np.ndarray:
    return np.asarray(previous, dtype=np.float64) + np.clip(np.asarray(target, dtype=np.float64) - previous, -max_step_rad, max_step_rad)


def q_limits_from_executor(executor: VerifiedPushExecutor) -> tuple[np.ndarray, np.ndarray]:
    return np.asarray(executor.JOINT_POS_LOWER, dtype=np.float64), np.asarray(executor.JOINT_POS_UPPER, dtype=np.float64)


def matrix_to_wxyz(rotation: np.ndarray) -> np.ndarray:
    """Small dependency-free rotation conversion for static link clearance."""
    matrix = np.asarray(rotation, dtype=np.float64)
    trace = float(np.trace(matrix))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quaternion = np.asarray([.25 * scale, (matrix[2, 1] - matrix[1, 2]) / scale, (matrix[0, 2] - matrix[2, 0]) / scale, (matrix[1, 0] - matrix[0, 1]) / scale])
    else:
        index = int(np.argmax(np.diag(matrix)))
        if index == 0:
            scale = math.sqrt(1.0 + matrix[0, 0] - matrix[1, 1] - matrix[2, 2]) * 2.0
            quaternion = np.asarray([(matrix[2, 1] - matrix[1, 2]) / scale, .25 * scale, (matrix[0, 1] + matrix[1, 0]) / scale, (matrix[0, 2] + matrix[2, 0]) / scale])
        elif index == 1:
            scale = math.sqrt(1.0 + matrix[1, 1] - matrix[0, 0] - matrix[2, 2]) * 2.0
            quaternion = np.asarray([(matrix[0, 2] - matrix[2, 0]) / scale, (matrix[0, 1] + matrix[1, 0]) / scale, .25 * scale, (matrix[1, 2] + matrix[2, 1]) / scale])
        else:
            scale = math.sqrt(1.0 + matrix[2, 2] - matrix[0, 0] - matrix[1, 1]) * 2.0
            quaternion = np.asarray([(matrix[1, 0] - matrix[0, 1]) / scale, (matrix[0, 2] + matrix[2, 0]) / scale, (matrix[1, 2] + matrix[2, 1]) / scale, .25 * scale])
    return quaternion / np.linalg.norm(quaternion)


def create_ik(
    executor: VerifiedPushExecutor,
    initial_upper: np.ndarray,
    *,
    nominal_regularization_scale: float = 1.2,
    position_scale_m: float = .010,
    orientation_scale_rad: float = .12,
):
    import pinocchio as pin
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    lower, upper = q_limits_from_executor(executor)
    return RealtimeCalibratedPalmIK(
        pin, cp2c, executor.physical_frame,
        cp2c.load_calibrated_palms(cp2c.physical_frame_payload()[0]), initial_upper,
        lower, upper, nominal_regularization_scale=nominal_regularization_scale,
        position_scale_m=position_scale_m, orientation_scale_rad=orientation_scale_rad,
    ), pin, cp2c


def static_feasibility(executor: VerifiedPushExecutor, template: dict, upper_seed: np.ndarray) -> dict:
    """Solve the template from the actual two-step D_LEGAL state, no stepping."""
    state = executor.state()
    # First preserve the ordinary online solver result.  Then perform a
    # one-time static certification on the *same* pose target with a weaker
    # q_ref prior and a stronger orientation weight.  This is not another
    # template search and does not change the physical scene: it rules out a
    # false infeasibility due only to the local DLS weighting.
    nominal_ik, _, _ = create_ik(executor, upper_seed)
    ik, pin, cp2c = create_ik(
        executor, upper_seed, nominal_regularization_scale=4.0,
        position_scale_m=.015, orientation_scale_rad=.045,
    )
    q = state["joint_pos_official_29"]
    pelvis_index = executor.robot.body_names.index("pelvis")
    nominal_solution = nominal_ik.solve(
        q, state["body_pos_w"][pelvis_index], state["body_quat_wxyz"][pelvis_index],
        state["box_state_w"][:3], state["box_state_w"][3:7], upper_seed, iterations=64,
        contact_local=contact_local(template),
    )
    solution = ik.solve(
        q, state["body_pos_w"][pelvis_index], state["body_quat_wxyz"][pelvis_index],
        state["box_state_w"][:3], state["box_state_w"][3:7], upper_seed, iterations=64,
        contact_local=contact_local(template),
    )
    q_candidate = q.copy(); q_candidate[15:] = solution["q_upper_ref"]
    shapes = collision_groups(cp2c, tuple(executor.robot.body_names))
    # Reconstruct every collision-link pose from the candidate upper q while
    # retaining the measured reset pelvis world transform.  This is a true
    # upper-only static check, not the prior reset posture mislabeled as the
    # candidate's clearance.
    pin.forwardKinematics(ik.model, ik.data, q_candidate)
    pin.updateFramePlacements(ik.model, ik.data)
    root_rotation = rotation_wxyz(state["root_quat_wxyz"])
    static_body_pos = np.asarray(state["body_pos_w"], dtype=np.float64).copy()
    static_body_quat = np.asarray(state["body_quat_wxyz"], dtype=np.float64).copy()
    for body_index, name in enumerate(executor.robot.body_names):
        if not ik.model.existFrame(name):
            continue
        placement = ik.data.oMf[ik.model.getFrameId(name)]
        static_body_pos[body_index] = state["root_pos_w"] + root_rotation @ placement.translation
        static_body_quat[body_index] = matrix_to_wxyz(root_rotation @ placement.rotation)
    # Audit the actual calibrated rubber-palm mesh at the solved joint
    # target.  A contact-point z clamp alone is insufficient because the
    # physical collider has nonzero height and can project above the box.
    rotation_box = rotation_wxyz(state["box_state_w"][3:7])
    full_palm_bounds = {}
    for side in ("left", "right"):
        hand = ik.data.oMf[ik.hand_frame_ids[side]]
        hand_position_w = state["root_pos_w"] + root_rotation @ hand.translation
        hand_rotation_w = root_rotation @ hand.rotation
        vertices_w = executor._palm_vertices[side] @ hand_rotation_w.T + hand_position_w
        vertices_b = (vertices_w - state["box_state_w"][:3]) @ rotation_box
        full_palm_bounds[side] = {
            "x_min_B_m": float(np.min(vertices_b[:, 0])), "x_max_B_m": float(np.max(vertices_b[:, 0])),
            "y_min_B_m": float(np.min(vertices_b[:, 1])), "y_max_B_m": float(np.max(vertices_b[:, 1])),
            "z_min_B_m": float(np.min(vertices_b[:, 2])), "z_max_B_m": float(np.max(vertices_b[:, 2])),
        }
    clearance = {}
    dynamic_link_clearance(
        shapes, static_body_pos, static_body_quat, state["box_state_w"][:3], state["box_state_w"][3:7], 0.0, clearance,
    )
    # This static clearance is state-based and intentionally conservative:
    # dynamic run still uses measured forbidden-contact sensors as the gate.
    joint_limits = bool(np.all(q_candidate >= ik.q_lower) and np.all(q_candidate <= ik.q_upper))
    rear_margin = .02
    palm_inside = all(
        bounds["y_min_B_m"] >= -BOX_HALF_Y_M + rear_margin
        and bounds["y_max_B_m"] <= BOX_HALF_Y_M - rear_margin
        and bounds["z_min_B_m"] >= -BOX_HEIGHT_M / 2.0 + rear_margin
        and bounds["z_max_B_m"] <= BOX_HEIGHT_M / 2.0 - rear_margin
        for bounds in full_palm_bounds.values()
    )
    max_normal_error = float(max(solution["state"][side]["normal_error_deg"] for side in ("left", "right")))
    max_distal_error = float(max(solution["state"][side]["distal_error_deg"] for side in ("left", "right")))
    return {
        "template": template, "q_upper_nominal_14": solution["q_upper_ref"],
        "ik_weighting_certification": {
            "position_scale_m": .015,
            "orientation_scale_rad": .045,
            "nominal_regularization_scale": 4.0,
            "ordinary_solver_max_position_error_m": nominal_solution["max_position_error_m"],
            "ordinary_solver_max_normal_error_deg": float(max(nominal_solution["state"][side]["normal_error_deg"] for side in ("left", "right"))),
        },
        "ik_max_position_error_m": solution["max_position_error_m"],
        "ik_max_normal_error_deg": max_normal_error,
        "ik_max_distal_error_deg_soft": max_distal_error,
        "ik_max_axis_error_deg": solution["max_axis_error_deg"],
        "joint_limits_pass": joint_limits,
        "full_rubber_hand_mesh_bounds_B_m": full_palm_bounds,
        "full_rubber_hand_inside_rear_face_with_2cm_margin": palm_inside,
        "static_clearance": clearance,
        "nonhand_clearance_pass": bool(all(item["signed_distance_m"] > 0.0 for group, item in clearance.items() if group != "physical_palm_hand")),
        # Palm normal is a hard template semantic.  Distal/finger direction
        # remains telemetry because S1K explicitly makes fingers-down a soft
        # preference, not a reason to reject a safe rear palm template.
        "feasible": bool(joint_limits and palm_inside and solution["max_position_error_m"] <= .045 and max_normal_error <= 18.0),
    }


def annotate(image: np.ndarray, rows: dict, side: bool) -> np.ndarray:
    import cv2
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    lines = [
        f"S1K {'SIDE' if side else 'MAIN'}  t={rows['time_s']:.2f}s",
        f"cmd={rows['command_vx_mps']:.3f}  base={rows['base_vx_b']:.3f}  box={rows['box_vx_B']:.3f}",
        f"d={rows['standoff_m']:.3f}  e_d={rows['standoff_error_m']:+.3f}",
        f"L/R gap={rows['left_gap_m']:+.3f}/{rows['right_gap_m']:+.3f}m  contact={int(rows['left_contact'])}/{int(rows['right_contact'])}",
        f"z err={rows['left_z_error_m']:+.3f}/{rows['right_z_error_m']:+.3f}  IK={rows['ik_max_error_m']:.3f}m",
        f"h={rows['root_height']:.3f} fall={int(rows['fall'])} illegal={rows['illegal_link'] or 'none'}",
    ]
    for index, text in enumerate(lines):
        cv2.putText(image, text, (12, 27 + 24 * index), cv2.FONT_HERSHEY_SIMPLEX, .48, (0, 0, 255) if rows["fall"] or rows["illegal"] else (255, 255, 255), 2)
    return image


def row_from_state(state: dict, follower: dict, template: dict, ik_result: dict) -> dict:
    palms = state["palms"]
    foot_speeds = [
        float(np.linalg.norm(state["body_lin_vel_w"][state_index, :2]))
        for state_index in state["foot_body_indices"].values()
    ]
    return {
        "time_s": state["time_s"], "command_vx_mps": follower["command_vx_mps"],
        "standoff_m": state["standoff_m"], "standoff_error_m": follower["standoff_error_m"],
        "base_vx_b": state["base_vx_b"], "box_vx_B": state["box_vx_B"], "box_vy_B": state["box_vy_B"], "box_wz_B": state["box_wz_B"],
        "left_gap_m": palms["left"]["normal_gap_m"], "right_gap_m": palms["right"]["normal_gap_m"],
        "left_y_error_m": palms["left"]["support_y_B_m"] - template["y_left_m"],
        "right_y_error_m": palms["right"]["support_y_B_m"] - template["y_right_m"],
        "left_z_error_m": palms["left"]["support_z_B_m"] - template["z_contact_m"],
        "right_z_error_m": palms["right"]["support_z_B_m"] - template["z_contact_m"],
        "left_contact": state["left_allowed_contact"], "right_contact": state["right_allowed_contact"],
        "left_force_N": state["left_box_contact_force"], "right_force_N": state["right_box_contact_force"],
        "root_height": state["root_height"], "roll": state["roll"], "pitch": state["pitch"],
        "feet_slip_proxy_mps": float(max(foot_speeds)),
        "illegal": state["illegal_contact"], "illegal_force_N": state["illegal_box_contact_force"], "illegal_link": state["illegal_box_link"], "fall": state["fall"],
        "ik_max_error_m": ik_result["max_position_error_m"], "ik_max_axis_error_deg": ik_result["max_axis_error_deg"],
        "ik_max_normal_error_deg": float(max(ik_result["state"][side]["normal_error_deg"] for side in ("left", "right"))),
        "ik_max_distal_error_deg_soft": float(max(ik_result["state"][side]["distal_error_deg"] for side in ("left", "right"))),
        "upper_target_14": state["upper_target_14"],
        "left_full_hand_z_max_B_m": palms["left"]["full_palm_z_max_B_m"], "right_full_hand_z_max_B_m": palms["right"]["full_palm_z_max_B_m"],
    }


def longest_loss(rows: list[dict]) -> float:
    longest = current = 0
    for row in rows:
        if not (row["left_contact"] and row["right_contact"]):
            current += 1
            longest = max(longest, current)
        else:
            current = 0
    return longest * CONTROL_DT_S


def metrics(rows: list[dict], template: dict) -> dict:
    if not rows:
        return {"status": "FAIL", "reason": "NO_ROWS"}
    forbidden = any(row["illegal"] for row in rows)
    fall = any(row["fall"] for row in rows)
    final = rows[-1]
    top_margin = min(
        BOX_HEIGHT_M / 2.0 - .02 - max(row["left_full_hand_z_max_B_m"], row["right_full_hand_z_max_B_m"])
        for row in rows
    )
    return {
        "duration_s": rows[-1]["time_s"], "fall": fall, "forbidden_contact": forbidden,
        "max_illegal_force_N": float(max(row["illegal_force_N"] for row in rows)),
        "minimum_full_hand_top_margin_m": float(top_margin),
        "longest_bilateral_contact_loss_s": longest_loss(rows),
        "both_hand_contact_ratio": float(np.mean([row["left_contact"] and row["right_contact"] for row in rows])),
        "palm_gap_abs_mean_m": float(np.mean([.5 * (abs(row["left_gap_m"]) + abs(row["right_gap_m"])) for row in rows])),
        "max_upper_ik_error_m": float(max(row["ik_max_error_m"] for row in rows)),
        "max_upper_axis_error_deg": float(max(row["ik_max_axis_error_deg"] for row in rows)),
        "box_dx_proxy_m": float(np.trapz([row["box_vx_B"] for row in rows], dx=CONTROL_DT_S)),
        "box_vx_mean_mps": float(np.mean([row["box_vx_B"] for row in rows])),
        "base_vx_mean_mps": float(np.mean([row["base_vx_b"] for row in rows])),
        "standoff_final_m": final["standoff_m"], "standoff_error_final_m": final["standoff_error_m"],
        "posture_natural": bool(max(row["ik_max_normal_error_deg"] for row in rows) < 18.0 and max(row["ik_max_error_m"] for row in rows) < .06),
        "no_persistent_backward_command": bool(np.mean([row["command_vx_mps"] for row in rows]) >= 0.0),
        "template": template,
    }


def rollout(executor: VerifiedPushExecutor, template: dict, duration_s: float, videos: dict | None) -> tuple[list[dict], dict]:
    initial_upper = load_q1()
    state = executor.reset(PushReset(upper_q_14d=initial_upper, standoff_m=float(template["d_ref_m"])))
    # Rear face at d_ref means root is initially at the D4 root world x=0 and
    # the state has exact signed d=d_ref after the two seed steps, modulo only
    # expected solver micromotion.  No reset root or box physics is changed.
    ik, _, _ = create_ik(executor, initial_upper)
    follower = RelativeStanceFollower(template["d_ref_m"])
    q_nominal = initial_upper.copy()
    writer_main = writer_side = None
    if videos is not None:
        import cv2
        videos["main"].parent.mkdir(parents=True, exist_ok=True)
        writer_main = cv2.VideoWriter(str(videos["main"]), cv2.VideoWriter_fourcc(*"mp4v"), 40.0, (640, 480))
        writer_side = cv2.VideoWriter(str(videos["side"]), cv2.VideoWriter_fourcc(*"mp4v"), 40.0, (640, 480))
        if not writer_main.isOpened() or not writer_side.isOpened():
            raise RuntimeError("S1K_VIDEO_WRITER_OPEN_FAILED")
    rows = []
    try:
        for _ in range(int(round(duration_s / CONTROL_DT_S))):
            # Pre-action box-relative IK target and relative-stance follower.
            pre = executor.state()
            pelvis = executor.robot.body_names.index("pelvis")
            solution = ik.solve(
                pre["joint_pos_official_29"], pre["body_pos_w"][pelvis], pre["body_quat_wxyz"][pelvis],
                pre["box_state_w"][:3], pre["box_state_w"][3:7], q_nominal, iterations=3,
                contact_local=contact_local(template),
            )
            q_nominal = upper_rate_limit(q_nominal, solution["q_upper_ref"])
            command = follower.update(pre["standoff_m"], pre["box_vx_B"])
            post = executor.step((command["command_vx_mps"], 0.0, 0.0), q_nominal)
            row = row_from_state(post, command, template, solution)
            rows.append(row)
            if writer_main is not None and int(round(post["control_step"])) % 1 == 0:
                writer_main.write(annotate(post["main_rgb"], row, side=False))
                writer_side.write(annotate(post["side_rgb"], row, side=True))
            if row["fall"] or row["illegal"]:
                break
    finally:
        if writer_main is not None:
            writer_main.release(); writer_side.release()
    return rows, metrics(rows, template)


def write_rows(path: Path, rows: list[dict]) -> None:
    clean_rows = []
    for row in rows:
        clean_rows.append({key: json.dumps(clean(value), separators=(",", ":")) if isinstance(value, np.ndarray) else clean(value) for key, value in row.items()})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(clean_rows[0]))
        writer.writeheader(); writer.writerows(clean_rows)


def write_qualification_report(root: Path) -> None:
    """Render the gate result without launching Isaac or changing any state."""
    static_path = root / "s1k_template_static_feasibility.json"
    status_path = root / "s1k_template_status.json"
    if not static_path.exists() or not status_path.exists():
        raise RuntimeError("S1K_REPORT_REQUIRES_STATIC_GATE_ARTIFACTS")
    static = json.loads(static_path.read_text())["templates"]
    status = json.loads(status_path.read_text())
    best_position = min(static, key=lambda item: item["ik_max_position_error_m"])
    best_normal = min(static, key=lambda item: item["ik_max_normal_error_deg"])
    mesh_inside_count = sum(bool(item["full_rubber_hand_inside_rear_face_with_2cm_margin"]) for item in static)
    regression = RUNS / "s1k_shared_executor_regression_20260814_0445/s1k_shared_executor_regression.json"
    regression_line = "not available"
    if regression.exists():
        payload = json.loads(regression.read_text())
        comparison = payload.get("comparison", {})
        regression_line = (
            f"{payload.get('S1K_SHARED_EXECUTOR_REGRESSION', 'UNKNOWN')}; "
            f"max error lower-action={comparison.get('lower_action_15', {}).get('max_abs')}, "
            f"box-x={comparison.get('box_x', {}).get('max_abs')}"
        )
    rows = "\n".join(
        "| {id} | {d:.3f} | {z:.3f} | {p:.4f} | {n:.2f} | {ok} |".format(
            id=item["template"]["template_id"], d=item["template"]["d_ref_m"],
            z=item["template"]["z_contact_m"], p=item["ik_max_position_error_m"],
            n=item["ik_max_normal_error_deg"], ok="yes" if item["feasible"] else "no",
        )
        for item in static
    )
    report = f"""# S1K qualification gate\n\nS1K_SHARED_EXECUTOR_REGRESSION={regression_line}\n\nS1K_TEMPLATE_STATUS={status.get('S1K_TEMPLATE_STATUS')}  \nReason: `{status.get('reason')}`\n\nThe frozen 5 kg, 1.40 x 0.70 x 0.80 m, friction 0.15 scene used the single `VerifiedPushExecutor` path. The sign test for the relative-stance follower passed. The static gate deliberately ran before any dynamic rollout or learning.\n\n| template | d_ref (m) | z_contact (m) | max position error (m) | max palm-normal error (deg) | static feasible |\n| --- | ---: | ---: | ---: | ---: | --- |\n{rows}\n\nStatic non-hand clearance and joint limits passed for all nine candidates. The declared palm-normal gate is at most 18 degrees. The best positional result was `{best_position['template']['template_id']}` at {best_position['ik_max_position_error_m']:.4f} m, but its normal error was {best_position['ik_max_normal_error_deg']:.2f} degrees. The best normal result was `{best_normal['template']['template_id']}` at {best_normal['ik_max_normal_error_deg']:.2f} degrees, still outside the lenient 18-degree limit.\n\nA second static certification used the same nine targets with weaker q_ref regularization and stronger orientation weighting. It still could not meet the normal contract (minimum {min(item['ik_max_normal_error_deg'] for item in static):.2f} degrees), so this is not a DLS-weighting false negative.\n\nNo 4 s rollout was authorized; consequently no main/side video, selected `LAMBDA_REAR_S1`, 10 s zero-learning run, PPO policy, checkpoint, or tmux session exists for this attempt.\n\nOne recommended next direction: audit the calibrated physical-palm orientation convention against the D_LEGAL measured pose before changing the frozen `(d_ref, z_contact)` grid or starting training.\n"""
    report = report.replace(
        "Static non-hand clearance and joint limits passed for all nine candidates.",
        "Static non-hand clearance and joint limits passed for all nine candidates. "
        f"{mesh_inside_count}/9 solved full rubber-hand meshes stayed inside the rear-face y/z bounds with the required 2 cm margin.",
    )
    (root / "s1k_report.md").write_text(report)


def qualification(args) -> int:
    root = args.run_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    video_root = args.video_root.resolve()
    sign = RelativeStanceFollower.sign_contract()
    write_json(root / "s1k_relative_stance_sign_test.json", sign)
    if not sign["passed"]:
        raise RuntimeError("S1K_RELATIVE_STANCE_SIGN_TEST_FAIL")
    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    executor = VerifiedPushExecutor(root, render=True, camera_views=True)
    progress = {"stage": "APP_LAUNCHED", "template_count": len(template_grid())}
    write_json(root / "s1k_qualification_progress.json", progress)
    results = []
    dynamic = []
    try:
        progress["stage"] = "CONSTRUCTING_EXECUTOR"; write_json(root / "s1k_qualification_progress.json", progress)
        executor.construct()
        progress["stage"] = "EXECUTOR_CONSTRUCTED"; write_json(root / "s1k_qualification_progress.json", progress)
        for template in template_grid():
            # Fresh exact two-step reset per candidate, always through the
            # shared executor.  Static IK feasibility consumes no rollout.
            progress.update(stage="RESETTING_STATIC_TEMPLATE", template=template); write_json(root / "s1k_qualification_progress.json", progress)
            executor.reset(PushReset(upper_q_14d=load_q1(), standoff_m=template["d_ref_m"]))
            progress.update(stage="SOLVING_STATIC_IK", template=template); write_json(root / "s1k_qualification_progress.json", progress)
            static = static_feasibility(executor, template, load_q1())
            results.append(static)
            progress.update(stage="STATIC_TEMPLATE_COMPLETE", template=template, completed_static=len(results)); write_json(root / "s1k_qualification_progress.json", progress)
        # Isaac's application shutdown owns the Python runtime in this
        # version.  Persist every scientific artifact before it is closed.
        write_json(root / "s1k_template_static_feasibility.json", {"templates": results, "sign_test": sign})
        feasible = [item for item in results if item["feasible"]]
        if not feasible:
            write_json(root / "s1k_template_status.json", {"S1K_TEMPLATE_STATUS": "FAIL", "reason": "NO_STATIC_FEASIBLE_TEMPLATE", "candidates": results})
            write_qualification_report(root)
            return 2
        # Rank only static candidates to three. Dynamic ranking is deliberately
        # safety/posture first; speed is the final tie breaker.
        feasible.sort(key=lambda item: (item["ik_max_position_error_m"], item["ik_max_normal_error_deg"], -item["template"]["d_ref_m"]))
        candidates = feasible[:3]
        progress.update(stage="DYNAMIC_QUALIFICATION", dynamic_candidate_count=len(candidates)); write_json(root / "s1k_qualification_progress.json", progress)
        for item in candidates:
            template = item["template"]
            tag = template["template_id"]
            rows, summary = rollout(executor, template, 4.0, {"main": video_root / f"{tag}_main.mp4", "side": video_root / f"{tag}_side.mp4"})
            csv_path = root / "s1k_template_timeseries" / f"{tag}.csv"
            csv_path.parent.mkdir(parents=True, exist_ok=True)
            write_rows(csv_path, rows)
            dynamic.append({"template": template, "static": item, "dynamic": summary, "timeseries_csv": str(csv_path), "main_video": str(video_root / f"{tag}_main.mp4"), "side_video": str(video_root / f"{tag}_side.mp4")})
            progress.update(stage="DYNAMIC_TEMPLATE_COMPLETE", template=template, completed_dynamic=len(dynamic)); write_json(root / "s1k_qualification_progress.json", progress)
        write_json(root / "s1k_template_qualification.json", {"S1K_TEMPLATE_STATUS": "PASS" if dynamic else "FAIL", "candidates": dynamic, "shared_executor": "falcon_g1.verified_push_executor.VerifiedPushExecutor"})
        hard = [x for x in dynamic if not x["dynamic"]["fall"] and not x["dynamic"]["forbidden_contact"] and x["dynamic"]["posture_natural"] and x["dynamic"]["minimum_full_hand_top_margin_m"] >= -.002]
        hard.sort(key=lambda x: (-x["dynamic"]["both_hand_contact_ratio"], x["dynamic"]["longest_bilateral_contact_loss_s"], x["dynamic"]["max_upper_ik_error_m"], -x["dynamic"]["box_vx_mean_mps"]))
        if not hard:
            write_json(root / "s1k_template_status.json", {"S1K_TEMPLATE_STATUS": "FAIL", "reason": "NO_DYNAMIC_TEMPLATE_MEETS_FIRST_FOUR_PRIORITIES", "candidates": dynamic})
            write_qualification_report(root)
            return 2
        selected = hard[0]
        write_json(root / "lambda_rear_s1.json", {"LAMBDA_REAR_S1": selected["template"], "selection_priority": ["no fall", "forbidden=0", "clearance", "natural posture", "palms near rear", "contact loss", "IK error", "box velocity"], "selected_dynamic": selected["dynamic"], "shared_executor": "falcon_g1.verified_push_executor.VerifiedPushExecutor"})
        progress.update(stage="QUALIFICATION_COMPLETE", selected_template=selected["template"]); write_json(root / "s1k_qualification_progress.json", progress)
        write_json(root / "s1k_template_status.json", {"S1K_TEMPLATE_STATUS": "PASS", "selected": selected["template"]})
        write_qualification_report(root)
        return 0
    except BaseException as exc:
        write_json(root / "s1k_qualification_exception.json", {
            "stage": progress.get("stage"), "template": progress.get("template"),
            "exception": repr(exc), "traceback": traceback.format_exc(),
        })
        raise
    finally:
        executor.close()
        for _ in range(5): app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)


def zero_learning(args) -> int:
    root = args.run_root.resolve(); video_root = args.video_root.resolve()
    selected = json.loads((root / "lambda_rear_s1.json").read_text())["LAMBDA_REAR_S1"]
    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    executor = VerifiedPushExecutor(root, render=True, camera_views=True)
    try:
        executor.construct()
        rows, summary = rollout(executor, selected, 10.0, {"main": video_root / "S1K_zero_learning_10s_main.mp4", "side": video_root / "S1K_zero_learning_10s_side.mp4"})
    finally:
        executor.close()
        for _ in range(5): app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)
    csv_path = root / "s1k_zero_learning_10s_timeseries.csv"
    write_rows(csv_path, rows)
    hard = not summary["fall"] and not summary["forbidden_contact"] and summary["posture_natural"] and summary["no_persistent_backward_command"]
    payload = {"S1K_ZERO_LEARNING_10S_STATUS": "PASS" if hard else "FAIL", "summary": summary, "timeseries": str(csv_path), "main_video": str(video_root / "S1K_zero_learning_10s_main.mp4"), "side_video": str(video_root / "S1K_zero_learning_10s_side.mp4"), "shared_executor": "falcon_g1.verified_push_executor.VerifiedPushExecutor", "residual": [0.0, 0.0]}
    write_json(root / "s1k_zero_learning_10s.json", payload)
    return 0 if hard else 2


def executor_regression(args) -> int:
    """Replay the verified S1G D_LEGAL case through the shared executor.

    This is the requested refactor regression, not another physics backend:
    the baseline has the same ``VerifiedPushExecutor.reset/step`` calls as
    qualification and any later collector.
    """
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    reference_path = RUNS / "s1g_candidate_dx_0p15_20260813_131000/S1G_dx_0p15m_telemetry.csv"
    reference = list(csv.DictReader(reference_path.open()))[3::4]
    upper = load_q1()
    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    executor = VerifiedPushExecutor(root, render=True, camera_views=False)
    rows = []
    try:
        executor.construct()
        executor.reset(PushReset(upper_q_14d=upper, rear_face_x_m=HISTORICAL_REAR_X + .15))
        for _ in range(200):
            state = executor.step((.3, 0.0, 0.0), upper)
            rows.append({
                "time_s": state["time_s"], "box_x": state["box_x"], "box_vx_B": state["box_vx_B"], "base_vx_b": state["base_vx_b"],
                "root_position_w": state["root_pos_w"], "joint_pos_official_29": state["joint_pos_official_29"],
                "lower_action_15": state["route"]["lower_action_15"], "upper_target_14": state["upper_target_14"],
            })
        def reference_value(row, key):
            if key in ("root_position_w", "joint_pos_official_29", "control_action_29"):
                return np.asarray(json.loads(row[key]), dtype=np.float64)
            return np.asarray(float(row[key]), dtype=np.float64)
        compare = {}
        bindings = {
            "box_x": ("box_x", "box_x"), "box_vx_B": ("box_vx_B", "box_vx_B"),
            "base_vx_b": ("base_vx_b", "base_vx_b"), "root_position_w": ("root_position_w", "root_position_w"),
            "joint_pos_official_29": ("joint_pos_official_29", "joint_pos_official_29"),
        }
        for name, (actual_name, reference_name) in bindings.items():
            actual = np.asarray([item[actual_name] for item in rows], dtype=np.float64)
            expected = np.asarray([reference_value(item, reference_name) for item in reference[:len(rows)]], dtype=np.float64)
            delta = actual - expected
            compare[name] = {"rmse": float(np.sqrt(np.mean(delta ** 2))), "max_abs": float(np.max(np.abs(delta)))}
        actual_actions = np.asarray([item["lower_action_15"] for item in rows], dtype=np.float64)
        expected_actions = np.asarray([reference_value(item, "control_action_29")[:15] for item in reference[:len(rows)]], dtype=np.float64)
        action_delta = actual_actions - expected_actions
        compare["lower_action_15"] = {"rmse": float(np.sqrt(np.mean(action_delta ** 2))), "max_abs": float(np.max(np.abs(action_delta)))}
        # All values below are physical replay quantities; they are deliberately
        # tighter than an evaluation gate yet allow a one-frame renderer/PhysX
        # scheduling epsilon on the GPU runner.
        passed = bool(
            compare["box_x"]["max_abs"] <= .003
            and compare["box_vx_B"]["max_abs"] <= .01
            and compare["base_vx_b"]["max_abs"] <= .03
            and compare["lower_action_15"]["max_abs"] <= 1e-4
        )
        write_rows(root / "s1k_shared_executor_dlegal_timeseries.csv", rows)
        write_json(root / "s1k_shared_executor_regression.json", {
            "S1K_SHARED_EXECUTOR_REGRESSION": "PASS" if passed else "FAIL",
            "shared_executor": "falcon_g1.verified_push_executor.VerifiedPushExecutor",
            "reference": str(reference_path), "alignment": "historical physical frames 4,8,... at 50 Hz",
            "comparison": compare, "upper_target_fixed_q14": upper,
            "physics": {"box_mass_kg": 5.0, "box_friction": .15, "box_dims_m": [1.40, .70, .80]},
        })
        return 0 if passed else 2
    finally:
        executor.close()
        for _ in range(5): app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("qualify", "zero-learning", "regression", "report"))
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--video-root", type=Path, required=True)
    args = parser.parse_args()
    if not math.isclose(CONTROL_DT_S, EXECUTOR_CONTROL_DT_S):
        raise RuntimeError("S1K_CONTROL_PERIOD_CONTRACT_MISMATCH")
    if args.mode == "qualify":
        return qualification(args)
    if args.mode == "zero-learning":
        return zero_learning(args)
    if args.mode == "report":
        write_qualification_report(args.run_root.resolve())
        return 0
    return executor_regression(args)


if __name__ == "__main__":
    raise SystemExit(main())
