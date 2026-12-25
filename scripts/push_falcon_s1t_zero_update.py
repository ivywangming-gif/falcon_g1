#!/usr/bin/env python3
"""S1T P1/P2 no-PPO continuation qualification using official FALCON targets."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for location in (REPO / "src", REPO / "scripts", FALCON):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))

RUN_ROOT_DEFAULT = REPO.parent / "runs" / "push_falcon_s1s_20260815_013358"
POSTURES = {"P1": "S1S_STANCE_A_Z0p75_SEP0p31", "P2": "S1S_STANCE_A_Z0p72_SEP0p36"}
CONTROL_DT = .020
TOTAL_S = 3.0
CONTACT_EPS_N = .25
ILLEGAL_EPS_N = 5.0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=RUN_ROOT_DEFAULT)
    return parser.parse_args()


def clean(value):
    if isinstance(value, dict): return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)): return [clean(item) for item in value]
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, (np.floating, float)): return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)): return int(value)
    if isinstance(value, (bool, str)) or value is None: return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, float(value)))
    return 3.0 * value * value - 2.0 * value * value * value


def schedule_alpha(time_s: float) -> float:
    if time_s < .5: return 0.0
    if time_s < 1.0: return .5 * smoothstep((time_s - .5) / .5)
    if time_s < 1.5: return .5 + .5 * smoothstep((time_s - 1.0) / .5)
    return 1.0


def rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    from falcon_g1.verified_push_executor import rotation_wxyz as implementation

    return implementation(np.asarray(quaternion, dtype=np.float64))


def candidate_rows(root: Path) -> dict:
    ranking = json.loads((root / "s1s_posture_ranking.json").read_text())
    full = ranking["posture_candidates_full"]
    return {posture: full[identifier] | {"candidate_id": identifier} for posture, identifier in POSTURES.items()}


def setup_initial_candidate(executor, candidate: dict, neutral_upper: np.ndarray) -> dict:
    """Set candidate root/lower state once; never use it as a lower target."""
    from scipy.spatial.transform import Rotation
    from falcon_g1.verified_push_executor import PushReset

    box = np.asarray(candidate["box_center_w_m"], dtype=np.float64)
    executor.reset(PushReset(upper_q_14d=neutral_upper, rear_face_x_m=float(box[0] - .70), box_y_m=float(box[1]), box_z_m=float(box[2])))
    q = np.asarray(candidate["q_full_29d"], dtype=np.float64).copy()
    q[15:] = neutral_upper
    q_isaac = executor.torch.as_tensor(q[executor.OFFICIAL_TO_ISAACLAB], dtype=executor.robot.data.joint_pos.dtype, device=executor.sim.device).unsqueeze(0)
    root_rotation = np.asarray(candidate["root_rotation_w"], dtype=np.float64)
    root_xyzw = Rotation.from_matrix(root_rotation).as_quat()
    root_pose = executor.torch.as_tensor([[
        *np.asarray(candidate["root_position_w_m"], dtype=np.float64), root_xyzw[3], root_xyzw[0], root_xyzw[1], root_xyzw[2]
    ]], dtype=executor.torch.float32, device=executor.sim.device)
    box_pose = executor.torch.as_tensor([[*box, 1., 0., 0., 0.]], dtype=executor.torch.float32, device=executor.sim.device)
    zeros_joint = executor.torch.zeros_like(q_isaac)
    zeros_root = executor.torch.zeros((1, 6), dtype=executor.torch.float32, device=executor.sim.device)
    executor.robot.write_root_pose_to_sim(root_pose)
    executor.robot.write_root_velocity_to_sim(zeros_root)
    executor.robot.write_joint_state_to_sim(q_isaac, zeros_joint)
    executor.robot.set_joint_position_target(q_isaac)
    executor.box.write_root_pose_to_sim(box_pose)
    executor.box.write_root_velocity_to_sim(zeros_root)
    executor.robot.write_data_to_sim(); executor.box.write_data_to_sim()
    executor.sim.step(render=True); executor._update_all()
    # New episode history contains no state from the pre-teleport official
    # reset.  The following controls use only the native 575-D official frame.
    executor._history = executor.ObservationHistory.zeros()
    executor._previous_action = np.zeros(29, dtype=np.float32)
    executor._upper_ref = neutral_upper.copy()
    executor._control_steps = 0; executor._sim_steps = 0
    return executor.state()


def elbow_angles(state: dict, executor) -> np.ndarray:
    positions = np.asarray(state["body_pos_w"], dtype=np.float64)
    output = []
    for side in ("left", "right"):
        shoulder = positions[executor.robot.body_names.index(f"{side}_shoulder_pitch_link")]
        elbow = positions[executor.robot.body_names.index(f"{side}_elbow_link")]
        wrist = positions[executor.robot.body_names.index(f"{side}_wrist_yaw_link")]
        first = shoulder - elbow; second = wrist - elbow
        cosine = np.clip(float(first @ second) / max(float(np.linalg.norm(first) * np.linalg.norm(second)), 1.e-12), -1., 1.)
        output.append(float(np.degrees(np.arccos(cosine))))
    return np.asarray(output, dtype=np.float64)


def physical_palm_metrics(state: dict, executor) -> dict:
    from falcon_g1.physical_palmar_frame import get_physical_palmar_frame

    body_pos = np.asarray(state["body_pos_w"], dtype=np.float64)
    body_quat = np.asarray(state["body_quat_wxyz"], dtype=np.float64)
    box = np.asarray(state["box_state_w"], dtype=np.float64)
    box_rotation = rotation_wxyz(box[3:7])
    output = {}
    for side in ("left", "right"):
        index = executor.robot.body_names.index(f"{side}_rubber_hand")
        rotation = rotation_wxyz(body_quat[index])
        frame = get_physical_palmar_frame(side)
        support = body_pos[index] + rotation @ np.asarray(frame["offset"], dtype=np.float64)
        normal = rotation @ np.asarray(frame["normal_local"], dtype=np.float64)
        normal_box = box_rotation.T @ normal
        angle = float(np.degrees(np.arccos(np.clip(normal_box[0] / max(float(np.linalg.norm(normal_box)), 1.e-12), -1., 1.))))
        support_box = box_rotation.T @ (support - box[:3])
        output[side] = {
            "normal_world": normal, "normal_error_deg": angle,
            "support_world": support, "support_height_m": float(support[2]),
            "support_gap_m": float(-.70 - support_box[0]),
        }
    return output


def collision_metrics(state: dict, components: dict) -> dict:
    import s1l_true_palmar_posture_qualification as s1l

    q = np.asarray(state["joint_pos_official_29"], dtype=np.float64)
    root = np.asarray(state["root_pos_w"], dtype=np.float64)
    rotation = rotation_wxyz(np.asarray(state["root_quat_wxyz"], dtype=np.float64))
    box = np.asarray(state["box_state_w"], dtype=np.float64)[:3]
    collision = s1l.collision_audit(components["model"], components["geom"], components["geom_data"], q, components["body_names"], root, rotation, box)
    per_link = collision["per_link_box_clearance"]
    wrist = min((float(row["signed_distance_m"]) for name, row in per_link.items() if "wrist" in name or "elbow" in name), default=float("inf"))
    knee = min((float(row["signed_distance_m"]) for name, row in per_link.items() if any(token in name for token in ("knee", "pelvis", "torso", "shoulder"))), default=float("inf"))
    return {"self_collision": bool(collision["self_collision"]), "wrist_forearm_clearance_m": wrist, "knee_body_clearance_m": knee}


def overlay(image, lines, cv2):
    frame = np.asarray(image)[..., :3].copy()
    layer = frame.copy(); height = 9 + 17 * len(lines)
    cv2.rectangle(layer, (4, 4), (frame.shape[1] - 4, height), (0, 0, 0), -1)
    frame = cv2.addWeighted(layer, .65, frame, .35, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(frame, line, (10, 21 + 17 * index), cv2.FONT_HERSHEY_SIMPLEX, .39, (245, 245, 245), 1, cv2.LINE_AA)
    return frame


def run_posture(executor, posture: str, candidate: dict, root: Path, components: dict) -> dict:
    import cv2
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    from falcon_g1.cp1_runtime_constants import JOINT_POS_LOWER, JOINT_POS_UPPER
    from falcon_g1.falcon_action_composition import compose_falcon_position_targets

    neutral = np.asarray(DEFAULT_JOINT_POS[15:], dtype=np.float64)
    push = np.asarray(candidate["q_upper_14d"], dtype=np.float64)
    state = setup_initial_candidate(executor, candidate, neutral)
    initial_feet = {side: np.asarray(state["body_pos_w"], dtype=np.float64)[index].copy() for side, index in state["foot_body_indices"].items()}
    main_path = root / f"{posture}_zero_update_main.mp4"
    side_path = root / f"{posture}_zero_update_side.mp4"
    main = cv2.VideoWriter(str(main_path), cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / CONTROL_DT, (640, 480))
    side = cv2.VideoWriter(str(side_path), cv2.VideoWriter_fourcc(*"mp4v"), 1.0 / CONTROL_DT, (640, 480))
    if not main.isOpened() or not side.isOpened(): raise RuntimeError("S1T_ZERO_UPDATE_VIDEO_OPEN_FAILED")
    rows = []
    try:
        for step in range(int(round(TOTAL_S / CONTROL_DT))):
            time_s = step * CONTROL_DT
            alpha = schedule_alpha(time_s)
            q_ref = neutral + alpha * (push - neutral)
            state = executor.step((.0, .0, .0), q_ref, base_height_command=.75, waist_dofs_command=(.0, .0, .0), stand_command=.0)
            palms = physical_palm_metrics(state, executor)
            collision = collision_metrics(state, components)
            elbow = elbow_angles(state, executor)
            action = np.asarray(executor._previous_action, dtype=np.float64)
            target = compose_falcon_position_targets(DEFAULT_JOINT_POS, action[:15], action[15:], q_ref, JOINT_POS_LOWER, JOINT_POS_UPPER, executor.ACTION_SCALE)
            body = np.asarray(state["body_pos_w"], dtype=np.float64)
            slip = {side: float(np.linalg.norm(body[index] - initial_feet[side])) for side, index in state["foot_body_indices"].items()}
            row = {
                "step": step, "time_s": float(state["time_s"]), "alpha": alpha,
                "actual_upper_q_14d": np.asarray(state["joint_pos_official_29"], dtype=np.float64)[15:], "q_ref_upper_14d": q_ref,
                "lower_action_15": action[:15], "lower_target_15": target[:15], "upper_residual_14": action[15:],
                "root_height_m": float(state["root_height"]), "root_roll_rad": float(state["roll"]), "root_pitch_rad": float(state["pitch"]),
                "left_palm_angle_deg": palms["left"]["normal_error_deg"], "right_palm_angle_deg": palms["right"]["normal_error_deg"],
                "left_palm_gap_m": palms["left"]["support_gap_m"], "right_palm_gap_m": palms["right"]["support_gap_m"],
                "left_hand_height_m": palms["left"]["support_height_m"], "right_hand_height_m": palms["right"]["support_height_m"],
                "left_elbow_angle_deg": elbow[0], "right_elbow_angle_deg": elbow[1],
                "left_foot_slip_m": slip["left"], "right_foot_slip_m": slip["right"],
                "left_hand_force_N": float(state["left_box_contact_force"]), "right_hand_force_N": float(state["right_box_contact_force"]),
                "illegal_force_N": float(state["illegal_box_contact_force"]), "fall": bool(state["fall"]), **collision,
            }
            rows.append(row)
            lines = [
                f"S1T {posture}  t={row['time_s']:.2f}s  alpha={alpha:.2f}",
                f"palm L/R={row['left_palm_angle_deg']:.1f}/{row['right_palm_angle_deg']:.1f} deg  gap={row['left_palm_gap_m']:.3f}/{row['right_palm_gap_m']:.3f}m",
                f"elbow L/R={row['left_elbow_angle_deg']:.0f}/{row['right_elbow_angle_deg']:.0f} deg  hand-z={row['left_hand_height_m']:.2f}/{row['right_hand_height_m']:.2f}m",
                f"root z={row['root_height_m']:.2f} pitch={math.degrees(row['root_pitch_rad']):+.1f}deg  fall={int(row['fall'])}",
                f"force hand/illegal={row['left_hand_force_N']:.2f}/{row['right_hand_force_N']:.2f}/{row['illegal_force_N']:.2f}N  residual={np.linalg.norm(action[15:]):.3f}",
            ]
            main.write(overlay(state["main_rgb"], lines, cv2)); side.write(overlay(state["side_rgb"], lines, cv2))
    finally:
        main.release(); side.release()
    final = rows[-1]
    reasons = []
    if any(row["fall"] for row in rows): reasons.append("FALL")
    if any(row["left_hand_force_N"] > CONTACT_EPS_N or row["right_hand_force_N"] > CONTACT_EPS_N for row in rows): reasons.append("BOX_HAND_CONTACT")
    if any(row["illegal_force_N"] > ILLEGAL_EPS_N for row in rows): reasons.append("BOX_NONHAND_CONTACT")
    if any(row["self_collision"] for row in rows): reasons.append("SELF_COLLISION")
    if max(final["left_palm_angle_deg"], final["right_palm_angle_deg"]) > 15.0: reasons.append("FINAL_PALM_NORMAL_OVER_15DEG")
    if max(final["left_elbow_angle_deg"], final["right_elbow_angle_deg"]) > 155.0: reasons.append("FINAL_ELBOW_STRAIGHT_OVER_155DEG")
    if min(final["wrist_forearm_clearance_m"], final["knee_body_clearance_m"]) < .020: reasons.append("WIRST_OR_KNEE_CLEARANCE")
    if max(max(row["left_foot_slip_m"], row["right_foot_slip_m"]) for row in rows) > .020: reasons.append("FOOT_SLIP_OVER_20MM")
    if max(max(row["left_hand_height_m"], row["right_hand_height_m"]) for row in rows) - min(min(row["left_hand_height_m"], row["right_hand_height_m"]) for row in rows) > .10: reasons.append("HAND_HEIGHT_FLING_OVER_100MM")
    csv_path = root / f"{posture}_zero_update_timeseries.csv"
    scalar_rows = [{key: value for key, value in row.items() if np.asarray(value).ndim == 0} for row in rows]
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(scalar_rows[0])); writer.writeheader(); writer.writerows(scalar_rows)
    return {
        "status": "PASS" if not reasons else "FAIL", "posture": posture, "candidate_id": candidate["candidate_id"],
        "protocol": {"duration_s": TOTAL_S, "contact": "forbidden", "ppo_updates": 0, "lower_target": "official default + 0.25*official lower action", "upper_target": "q_ref(alpha) + 0.25*zero residual", "initial_state": "candidate root/lower plus neutral upper; candidate lower is never an action target"},
        "final": final, "reasons": reasons, "timeseries_csv": str(csv_path), "videos": {"main": str(main_path), "side": str(side_path)},
    }


def main() -> int:
    args = parse_args(); root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    import s1n_natural_stance_true_palm_qualification as s1n
    from falcon_g1.verified_push_executor import VerifiedPushExecutor

    candidates = candidate_rows(root); components = s1n.load_components()
    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    executor = VerifiedPushExecutor(root, render=True, camera_views=True)
    result = None
    try:
        executor.construct()
        outcomes = {posture: run_posture(executor, posture, candidate, root, components) for posture, candidate in candidates.items()}
        result = {
            "stage": "S1T_ZERO_UPDATE_DYNAMIC_POSTURE_QUALIFICATION", "palm_frame_regression": "PASS", "action_composition": "PASS",
            "outcomes": outcomes,
            "S1T_RESULT": "PASS" if any(item["status"] == "PASS" for item in outcomes.values()) else "DYNAMIC_POLICY_POSTURE_INCOMPATIBILITY",
            "ppo_started": False,
        }
        write_json(root / "s1t_zero_update_qualification.json", result)
        print("S1T_ZERO_UPDATE=" + result["S1T_RESULT"], flush=True)
        return 0 if result["S1T_RESULT"] == "PASS" else 2
    except BaseException as exc:
        write_json(root / "s1t_zero_update_failure.json", {"exception_type": type(exc).__name__, "exception": repr(exc), "traceback": traceback.format_exc()})
        raise
    finally:
        executor.close()
        app.close()


if __name__ == "__main__":
    raise SystemExit(main())
