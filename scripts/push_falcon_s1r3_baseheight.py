#!/usr/bin/env python3
"""S1R3: in-distribution base-height posture qualification.

All physics in this file is a frozen recovered official FALCON lower rollout.
It deliberately has no nonzero waist-pitch input, no lower-body IK, no PPO,
and no box velocity command.  The two modes are deliberately split so an
offline ergonomic IK result can never be mistaken for a physical smoke pass.
"""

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
RUNS = REPO.parent / "runs"
CONTROL_DT = 0.020
SETTLE_S = 2.0
TAIL_S = 0.5
STAND_COMMAND = 0.0
DISTANCES_M = (0.365, 0.405)
PRIMARY_HEIGHTS_M = (0.75, 0.70, 0.65, 0.60)
FALLBACK_HEIGHT_M = 0.55
CONTACT_HEIGHTS_M = (0.69, 0.72, 0.75)
TARGET_GAP_M = 0.060
HAND_CONTACT_N = 0.25
ILLEGAL_CONTACT_N = 5.0
FOOT_CONTACT_N = 5.0
MAX_TAIL_BASE_SPEED_MPS = 0.15
MAX_TAIL_ROOT_DRIFT_M = 0.025
MAX_TAIL_FOOT_DRIFT_M = 0.020
MIN_SUPPORT_FRACTION = 0.90
MIN_KNEE_CLEARANCE_M = 0.080
MIN_WRIST_CLEARANCE_M = 0.020

for location in (REPO / "src", REPO / "scripts", FALCON):
    if str(location) not in sys.path:
        sys.path.insert(0, str(location))


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def candidate_id(distance: float, height: float, z: float | None = None) -> str:
    result = f"S1R3_D{distance:.3f}_H{height:.2f}".replace(".", "p")
    return result if z is None else (result + f"_Z{z:.2f}").replace(".", "p")


def body_index(executor, name: str) -> int:
    return int(executor.robot.body_names.index(name))


def position(state: dict, executor, name: str) -> np.ndarray:
    return np.asarray(state["body_pos_w"], dtype=np.float64)[body_index(executor, name)].copy()


def pose_summary(state: dict, executor) -> dict:
    shoulders = np.stack((position(state, executor, "left_shoulder_pitch_link"), position(state, executor, "right_shoulder_pitch_link")))
    knees = {side: position(state, executor, f"{side}_knee_link") for side in ("left", "right")}
    feet = {side: position(state, executor, f"{side}_ankle_roll_link") for side in ("left", "right")}
    return {
        "time_s": float(state["time_s"]),
        "root_position_w_m": np.asarray(state["root_pos_w"], dtype=np.float64).copy(),
        "root_height_m": float(state["root_height"]),
        "root_pitch_rad": float(state["pitch"]),
        "base_velocity_body_mps": [float(state["base_vx_b"]), float(state["base_vy_b"]), float(state["base_wz_b"])],
        "pelvis_world_m": position(state, executor, "pelvis"),
        "shoulder_midpoint_world_m": np.mean(shoulders, axis=0),
        "knees_world_m": knees,
        "feet_world_m": feet,
        "joint_pos_official_29": np.asarray(state["joint_pos_official_29"], dtype=np.float64).copy(),
        "box_state_w": np.asarray(state["box_state_w"], dtype=np.float64).copy(),
        "actual_d_m": float(state["standoff_m"]),
        "left_hand_force_N": float(state["left_box_contact_force"]),
        "right_hand_force_N": float(state["right_box_contact_force"]),
        "illegal_force_N": float(state["illegal_box_contact_force"]),
        "illegal_link": str(state["illegal_box_link"]),
        "left_foot_force_N": float(state["left_foot_contact_force"]),
        "right_foot_force_N": float(state["right_foot_contact_force"]),
        "fall": bool(state["fall"]),
    }


def clearance_metrics(summary: dict, components: dict) -> dict:
    import s1l_true_palmar_posture_qualification as s1l
    import s1m_command_space_wholebody_qualification as s1m
    import s1n_natural_stance_true_palm_qualification as s1n

    q = np.asarray(summary["joint_pos_official_29"], dtype=np.float64)
    root = np.asarray(summary["root_position_w_m"], dtype=np.float64)
    root_R = s1n.rotation_wxyz(np.asarray(summary["root_quaternion_wxyz"], dtype=np.float64)) if "root_quaternion_wxyz" in summary else None
    if root_R is None:
        raise RuntimeError("S1R3_ROOT_QUATERNION_MISSING")
    q_full = s1m.compose_model_q(components["model"], components["policy_q_indices"], q[:15], q[15:])
    collision = s1l.collision_audit(components["model"], components["geom"], components["geom_data"], q_full, components["body_names"], root, root_R, np.asarray(summary["box_state_w"], dtype=np.float64)[:3])
    wrist = s1n.clearance_value(collision, lambda name: "wrist" in name or "elbow" in name)
    knee = s1n.clearance_value(collision, lambda name: any(token in name for token in ("knee", "pelvis", "torso", "shoulder")))
    all_clearance = s1n.clearance_value(collision, lambda _name: True)
    return {"collision": collision, "minimum_robot_box_clearance_m": all_clearance, "wrist_forearm_clearance_m": wrist, "knee_body_clearance_m": knee}


def settle(executor, components: dict, distance: float, height: float) -> dict:
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    from falcon_g1.verified_push_executor import PushReset

    initial_state = executor.reset(PushReset(upper_q_14d=DEFAULT_JOINT_POS[15:].copy(), standoff_m=distance))
    initial = pose_summary(initial_state, executor)
    initial["root_quaternion_wxyz"] = np.asarray(initial_state["root_quat_wxyz"], dtype=np.float64).copy()
    samples = []
    last_state = initial_state
    for _ in range(int(round(SETTLE_S / CONTROL_DT))):
        last_state = executor.step((0.0, 0.0, 0.0), DEFAULT_JOINT_POS[15:].copy(), base_height_command=height, waist_dofs_command=(0.0, 0.0, 0.0), stand_command=STAND_COMMAND)
        item = pose_summary(last_state, executor)
        item["root_quaternion_wxyz"] = np.asarray(last_state["root_quat_wxyz"], dtype=np.float64).copy()
        samples.append(item)
    final = samples[-1]
    tail = samples[-int(round(TAIL_S / CONTROL_DT)):]
    final_clearance = clearance_metrics(final, components)
    root_tail = np.asarray([row["root_position_w_m"] for row in tail], dtype=np.float64)
    speeds = np.asarray([math.hypot(row["base_velocity_body_mps"][0], row["base_velocity_body_mps"][1]) for row in tail], dtype=np.float64)
    foot_tail = {side: np.asarray([row["feet_world_m"][side] for row in tail], dtype=np.float64) for side in ("left", "right")}
    feet_displacement = {side: float(np.linalg.norm(final["feet_world_m"][side] - initial["feet_world_m"][side])) for side in ("left", "right")}
    root_drift = float(np.max(np.linalg.norm(root_tail - root_tail[0], axis=1)))
    foot_drift = float(max(np.max(np.linalg.norm(foot_tail[side] - foot_tail[side][0], axis=1)) for side in ("left", "right")))
    support = float(np.mean([row["left_foot_force_N"] >= FOOT_CONTACT_N and row["right_foot_force_N"] >= FOOT_CONTACT_N for row in tail]))
    reasons = []
    if any(row["fall"] for row in samples): reasons.append("FALL_DURING_SETTLE")
    if any(row["left_hand_force_N"] > HAND_CONTACT_N or row["right_hand_force_N"] > HAND_CONTACT_N or row["illegal_force_N"] > ILLEGAL_CONTACT_N for row in samples): reasons.append("ROBOT_BOX_CONTACT_DURING_SETTLE")
    if float(np.max(speeds)) > MAX_TAIL_BASE_SPEED_MPS: reasons.append("PERSISTENT_LOCOMOTION")
    if root_drift > MAX_TAIL_ROOT_DRIFT_M: reasons.append("ROOT_NOT_SETTLED")
    if foot_drift > MAX_TAIL_FOOT_DRIFT_M: reasons.append("FEET_NOT_SETTLED")
    if support < MIN_SUPPORT_FRACTION: reasons.append("BILATERAL_SUPPORT_INSUFFICIENT")
    if final_clearance["knee_body_clearance_m"] < MIN_KNEE_CLEARANCE_M: reasons.append("KNEE_BODY_CLEARANCE_UNDER_80MM")
    if abs(float(final["root_pitch_rad"])) > 0.40 or float(final["root_height_m"]) < 0.50: reasons.append("ABNORMAL_SQUAT_OR_LEAN")
    return {
        "candidate_id": candidate_id(distance, height), "d_init_m": distance, "base_height_command_m": height,
        "waist_dofs_command_rad": [0.0, 0.0, 0.0], "duration_s": SETTLE_S,
        "initial": initial, "settled": final, "tail": tail,
        "feet_displacement_m": feet_displacement, "last_0p5s": {"base_speed_max_mps": float(np.max(speeds)), "root_position_drift_max_m": root_drift, "foot_position_drift_max_m": foot_drift, "bilateral_support_fraction": support},
        "settled_clearance": final_clearance, "settle_pass": not reasons, "settle_gate_reasons": reasons,
    }


def elbow_angle_deg(model, data, q_full: np.ndarray, root: np.ndarray, root_R: np.ndarray, side: str) -> float:
    import pinocchio as pin
    pin.forwardKinematics(model, data, q_full); pin.updateFramePlacements(model, data)
    def frame(name: str) -> np.ndarray:
        return root + root_R @ data.oMf[model.getFrameId(name)].translation
    shoulder, elbow, wrist = frame(f"{side}_shoulder_pitch_link"), frame(f"{side}_elbow_link"), frame(f"{side}_wrist_yaw_link")
    first, second = shoulder - elbow, wrist - elbow
    return float(np.degrees(np.arccos(np.clip(np.dot(first, second) / (np.linalg.norm(first) * np.linalg.norm(second)), -1.0, 1.0))))


def ergonomic_candidate(stance: dict, z: float, reach: dict, components: dict) -> dict:
    import s1l_true_palmar_posture_qualification as s1l
    import s1m_command_space_wholebody_qualification as s1m
    import s1n_natural_stance_true_palm_qualification as s1n

    settled = stance["settled"]
    q = np.asarray(settled["joint_pos_official_29"], dtype=np.float64)
    root = np.asarray(settled["root_position_w_m"], dtype=np.float64)
    root_R = s1n.rotation_wxyz(np.asarray(settled["root_quaternion_wxyz"], dtype=np.float64))
    box = np.asarray(settled["box_state_w"], dtype=np.float64)[:3]
    target_box = box.copy(); target_box[0] -= TARGET_GAP_M
    upper, solve = s1m.solve_upper(components["model"], components["model"].createData(), q[:15], q[15:], q[15:], root, root_R, target_box, z, components["palms"], components["support_local"], components["upper_names"], components["policy_q_indices"], 0.40)
    q_full = s1m.compose_model_q(components["model"], components["policy_q_indices"], q[:15], upper)
    palms = s1m.palm_state(components["model"], components["model"].createData(), q_full, root, root_R, components["palms"], components["surface_vertices"], components["dorsal_vertices"], components["support_local"], box)
    collision = s1l.collision_audit(components["model"], components["geom"], components["geom_data"], q_full, components["body_names"], root, root_R, box)
    wrist = s1n.clearance_value(collision, lambda name: "wrist" in name or "elbow" in name)
    knee = s1n.clearance_value(collision, lambda name: any(token in name for token in ("knee", "pelvis", "torso", "shoulder")))
    gaps = {side: float(palms[side]["support_gap_m"]) for side in ("left", "right")}
    normals = {side: float(palms[side]["palm_normal_error_deg"]) for side in ("left", "right")}
    elbows = {side: elbow_angle_deg(components["model"], components["model"].createData(), q_full, root, root_R, side) for side in ("left", "right")}
    face_ok = all(palms[side]["support_bounds_B_m"]["min"][1] >= -0.33 and palms[side]["support_bounds_B_m"]["max"][1] <= 0.33 and palms[side]["support_bounds_B_m"]["min"][2] >= -0.38 and palms[side]["support_bounds_B_m"]["max"][2] <= 0.38 for side in ("left", "right"))
    dorsal_ok = all(palms[side]["dorsal_bounds_B_m"]["max"][0] <= palms[side]["support_bounds_B_m"]["max"][0] + .002 for side in ("left", "right"))
    limits_ok = bool(all(components["model"].lowerPositionLimit[i] <= q_full[i] <= components["model"].upperPositionLimit[i] for i in range(components["model"].nq)))
    reasons = []
    if collision["self_collision"]: reasons.append("SELF_COLLISION")
    if max(normals.values()) > 15.0: reasons.append("PALM_NORMAL_OVER_15DEG")
    if min(gaps.values()) < .020 or max(gaps.values()) > .100: reasons.append("PALM_GAP_OUTSIDE_20_TO_100MM")
    if wrist < MIN_WRIST_CLEARANCE_M: reasons.append("WRIST_FOREARM_CLEARANCE_UNDER_20MM")
    if knee < MIN_KNEE_CLEARANCE_M: reasons.append("KNEE_BODY_CLEARANCE_UNDER_80MM")
    if not face_ok: reasons.append("PALM_OUTSIDE_REASONABLE_REAR_FACE")
    if not dorsal_ok: reasons.append("DORSAL_SURFACE_LEADING")
    if not limits_ok: reasons.append("JOINT_LIMIT")
    if min(elbows.values()) < 85.0 or max(elbows.values()) > 135.0: reasons.append("ELBOW_OUTSIDE_85_TO_135DEG")
    return {
        "candidate_id": candidate_id(float(stance["d_init_m"]), float(stance["base_height_command_m"]), z), "stance_id": stance["candidate_id"], "d_init_m": stance["d_init_m"], "base_height_command_m": stance["base_height_command_m"], "z_contact_m": z,
        "q_upper_14d": upper, "q_full_29d": q_full, "solve": solve, "palms": palms, "collision": collision,
        "palm_gaps_m": gaps, "palm_normals_deg": normals, "elbow_angles_deg": elbows, "wrist_forearm_clearance_m": wrist, "knee_body_clearance_m": knee,
        "shoulder_reach_gain_x_m": float(reach["shoulder_reach_gain_x_m"]), "knee_forward_shift_x_m": float(reach["knee_forward_shift_x_m"]), "pelvis_forward_shift_x_m": float(reach["pelvis_forward_shift_x_m"]), "knee_clearance_loss_m": float(reach["knee_clearance_loss_m"]),
        "static_hard_gate_pass": not reasons, "hard_gate_reasons": reasons, "joint_limits_pass": limits_ok,
    }


def reach_analysis(stances: list[dict]) -> tuple[dict, dict]:
    by_id, output = {}, {"method": "world +X is the fixed box rear-face inward normal; gains are relative to the same-d_init H=0.75 settled state", "per_stance": {}}
    for distance in DISTANCES_M:
        rows = [item for item in stances if float(item["d_init_m"]) == distance]
        reference = next((item for item in rows if abs(float(item["base_height_command_m"]) - .75) < 1.e-8), None)
        if reference is None:
            continue
        ref = reference["settled"]
        ref_knee_x = float(np.mean([ref["knees_world_m"][side][0] for side in ("left", "right")]))
        for item in rows:
            current = item["settled"]
            knee_x = float(np.mean([current["knees_world_m"][side][0] for side in ("left", "right")]))
            data = {
                "d_init_m": distance, "base_height_command_m": item["base_height_command_m"],
                "shoulder_reach_gain_x_m": float(current["shoulder_midpoint_world_m"][0] - ref["shoulder_midpoint_world_m"][0]),
                "knee_forward_shift_x_m": float(knee_x - ref_knee_x),
                "pelvis_forward_shift_x_m": float(current["pelvis_world_m"][0] - ref["pelvis_world_m"][0]),
                "knee_clearance_loss_m": float(reference["settled_clearance"]["knee_body_clearance_m"] - item["settled_clearance"]["knee_body_clearance_m"]),
            }
            by_id[item["candidate_id"]] = data; output["per_stance"][item["candidate_id"]] = data
    return output, by_id


def rank_key(row: dict):
    elbows = list(row["elbow_angles_deg"].values())
    return (not row["static_hard_gate_pass"], float(np.mean([abs(value - 110.0) for value in elbows])), max(row["palm_normals_deg"].values()), -row["knee_body_clearance_m"], -row["wrist_forearm_clearance_m"], -row["shoulder_reach_gain_x_m"], float(np.mean([abs(value - TARGET_GAP_M) for value in row["palm_gaps_m"].values()])))


def select_top_three(rows: list[dict]) -> list[dict]:
    passing = sorted([item for item in rows if item["static_hard_gate_pass"]], key=rank_key)
    selected, used_stances = [], set()
    for item in passing:
        if item["stance_id"] in used_stances:
            continue
        selected.append(item); used_stances.add(item["stance_id"])
        if len(selected) == 3: return selected
    for item in passing:
        if item not in selected:
            selected.append(item)
        if len(selected) == 3: break
    return selected


def overlay_images(visualized: list[dict], all_rows: list[dict], image_root: Path, components: dict) -> dict:
    import cv2
    import s1n_natural_stance_true_palm_qualification as s1n
    source_rows = []
    lookup = {item["candidate_id"]: item for item in visualized}
    for item in visualized:
        stance = next(row for row in all_rows if row["candidate_id"] == item["stance_id"])
        source_rows.append({"candidate": {"candidate_id": item["candidate_id"]}, "stance": stance["settled"], "static": {"q_full_29d": item["q_full_29d"], "collision": item["collision"], "palm_normal_max_error_deg": max(item["palm_normals_deg"].values()), "support_gap_max_m": max(item["palm_gaps_m"].values()), "hard_gate_reasons": item["hard_gate_reasons"], "static_hard_gate_pass": item["static_hard_gate_pass"]}})
    raw = s1n.render_static_images(source_rows, image_root, components) if source_rows else {}
    side_frames = []
    for cid, views in raw.items():
        row = lookup[cid]
        lines = [
            f"{cid}  d={row['d_init_m']:.3f} Hcmd={row['base_height_command_m']:.2f}",
            f"reach={row['shoulder_reach_gain_x_m']*1000:+.1f}mm gap L/R={row['palm_gaps_m']['left']*1000:.0f}/{row['palm_gaps_m']['right']*1000:.0f}mm",
            f"normal L/R={row['palm_normals_deg']['left']:.1f}/{row['palm_normals_deg']['right']:.1f}deg elbow L/R={row['elbow_angles_deg']['left']:.1f}/{row['elbow_angles_deg']['right']:.1f}deg",
            f"knee={row['knee_body_clearance_m']*1000:.0f}mm wrist={row['wrist_forearm_clearance_m']*1000:.0f}mm",
            f"gate={'PASS' if row['static_hard_gate_pass'] else 'FAIL: ' + ','.join(row['hard_gate_reasons'])}",
        ]
        for view, path_text in views.items():
            path = Path(path_text); frame = cv2.imread(str(path))
            if frame is None: raise RuntimeError(f"S1R3_IMAGE_READ_FAILED:{path}")
            cv2.imwrite(str(path), s1n.overlay(frame, lines, cv2))
            if view == "side": side_frames.append(cv2.imread(str(path)))
    if side_frames:
        width = min(frame.shape[1] for frame in side_frames)
        resized = [cv2.resize(frame, (width, int(frame.shape[0] * width / frame.shape[1]))) for frame in side_frames]
        montage = np.vstack(resized)
        cv2.imwrite(str(image_root / "S1R3_BASEHEIGHT_SEED_MONTAGE.png"), montage)
        raw["montage"] = str(image_root / "S1R3_BASEHEIGHT_SEED_MONTAGE.png")
    return raw


def write_csv(path: Path, stances: list[dict], ergonomics: list[dict]) -> None:
    fields = ["candidate_id", "d_init_m", "base_height_command_m", "settle_pass", "settle_reasons", "actual_d_m", "root_height_m", "root_pitch_deg", "shoulder_gain_mm", "knee_shift_mm", "pelvis_shift_mm", "knee_clearance_mm"]
    reach = {item["stance_id"]: item for item in ergonomics}
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for item in stances:
            sample = reach.get(item["candidate_id"])
            writer.writerow({"candidate_id": item["candidate_id"], "d_init_m": item["d_init_m"], "base_height_command_m": item["base_height_command_m"], "settle_pass": item["settle_pass"], "settle_reasons": ";".join(item["settle_gate_reasons"]), "actual_d_m": item["settled"]["actual_d_m"], "root_height_m": item["settled"]["root_height_m"], "root_pitch_deg": math.degrees(item["settled"]["root_pitch_rad"]), "shoulder_gain_mm": None if sample is None else sample["shoulder_reach_gain_x_m"] * 1000.0, "knee_shift_mm": None if sample is None else sample["knee_forward_shift_x_m"] * 1000.0, "pelvis_shift_mm": None if sample is None else sample["pelvis_forward_shift_x_m"] * 1000.0, "knee_clearance_mm": item["settled_clearance"]["knee_body_clearance_m"] * 1000.0})


def write_report(run_root: Path, stances: list[dict], ergonomics: list[dict], selected: list[dict], status: str, images: dict | None = None) -> None:
    lines = ["# S1R3 In-Distribution Base-Height Posture Sweep", "", f"`S1R3_RESULT={status}`", "", "The official lower ONNX was frozen. Every trial used zero velocity, stance mode, and waist=[0,0,0]. No OOD pitch, PPO, reward change, or physics change was used.", "", "## Natural settles", ""]
    for item in stances:
        lines.append(f"- `{item['candidate_id']}`: pass={item['settle_pass']}; d={item['settled']['actual_d_m']:.3f} m; root={item['settled']['root_height_m']:.3f} m; knee clear={item['settled_clearance']['knee_body_clearance_m']*1000:.1f} mm; reasons=`{','.join(item['settle_gate_reasons']) or 'none'}`.")
    lines += ["", "## Ergonomic candidates", ""]
    for item in sorted(ergonomics, key=rank_key)[:8]:
        lines.append(f"- `{item['candidate_id']}`: pass={item['static_hard_gate_pass']}; gap={item['palm_gaps_m']['left']*1000:.1f}/{item['palm_gaps_m']['right']*1000:.1f} mm; normal={item['palm_normals_deg']['left']:.1f}/{item['palm_normals_deg']['right']:.1f} deg; elbow={item['elbow_angles_deg']['left']:.1f}/{item['elbow_angles_deg']['right']:.1f} deg; reasons=`{','.join(item['hard_gate_reasons']) or 'none'}`.")
    lines += ["", "## Selected seeds", ""]
    lines.extend(f"- `{item['candidate_id']}`" for item in selected)
    if images:
        lines += ["", f"Montage: `{images.get('montage', 'not generated')}`"]
    if not selected:
        lines += ["", "No in-distribution ergonomic seed exists after the permitted 0.55 m fallback. The montage, when present, shows only closest non-qualifying poses and is not a seed authorization."]
    (run_root / "s1r3_report.md").write_text("\n".join(lines) + "\n")


def run_static(run_root: Path, image_root: Path) -> dict:
    from falcon_g1.verified_push_executor import VerifiedPushExecutor
    import s1n_natural_stance_true_palm_qualification as s1n

    components = s1n.load_components()
    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    executor = VerifiedPushExecutor(run_root, render=False, camera_views=False)
    stances = []
    progress = {"stage": "LAUNCHING", "ppo_started": False, "training_started": False}
    write_json(run_root / "s1r3_progress.json", progress)
    try:
        executor.construct()
        heights = list(PRIMARY_HEIGHTS_M)
        for height in heights:
            for distance in DISTANCES_M:
                progress.update(stage="SETTLING", d_init_m=distance, base_height_command_m=height, completed=len(stances)); write_json(run_root / "s1r3_progress.json", progress)
                item = settle(executor, components, distance, height); stances.append(item)
                write_json(run_root / f"{item['candidate_id']}_settle.json", item)
        reach, reach_by_id = reach_analysis(stances)
        ergonomics = [ergonomic_candidate(stance, z, reach_by_id[stance["candidate_id"]], components) for stance in stances if stance["settle_pass"] for z in CONTACT_HEIGHTS_M]
        selected = select_top_three(ergonomics)
        fallback_used = False
        if not selected:
            fallback_used = True
            for distance in DISTANCES_M:
                item = settle(executor, components, distance, FALLBACK_HEIGHT_M); stances.append(item)
                write_json(run_root / f"{item['candidate_id']}_settle.json", item)
            reach, reach_by_id = reach_analysis(stances)
            ergonomics = [ergonomic_candidate(stance, z, reach_by_id[stance["candidate_id"]], components) for stance in stances if stance["settle_pass"] for z in CONTACT_HEIGHTS_M]
            selected = select_top_three(ergonomics)
        status = "ERGONOMIC_SEEDS_FOUND" if selected else "IN_DISTRIBUTION_FALCON_COMMAND_WORKSPACE_INSUFFICIENT"
        visualized = selected or sorted(ergonomics, key=rank_key)[:3]
        images = overlay_images(visualized, stances, image_root, components)
        candidates_payload = {"stage": "S1R3_ERGONOMIC_UPPER_SEED", "status": status, "target_gap_m": TARGET_GAP_M, "static_hard_gates": {"palm_normal_max_deg": 15.0, "palm_gap_range_m": [.020, .100], "wrist_forearm_min_m": MIN_WRIST_CLEARANCE_M, "knee_body_min_m": MIN_KNEE_CLEARANCE_M, "elbow_range_deg": [85.0, 135.0]}, "stances": stances, "ergonomic_candidates": ergonomics, "top_seed_ids": [item["candidate_id"] for item in selected], "visualized_candidate_ids": [item["candidate_id"] for item in visualized], "images": images, "fallback_0p55_used": fallback_used, "ppo_started": False, "training_started": False}
        ranking = {"stage": "S1R3_SEED_RANKING", "status": status, "ranking_order": [item["candidate_id"] for item in sorted([row for row in ergonomics if row["static_hard_gate_pass"]], key=rank_key)], "top3": selected, "selection_rule": "hard safety, natural elbow posture, palm normal, clearance, shoulder gain, then gap; prefer different lower stances"}
        write_json(run_root / "s1r3_base_height_reach_analysis.json", reach)
        write_json(run_root / "s1r3_seed_candidates.json", candidates_payload)
        write_json(run_root / "s1r3_seed_ranking.json", ranking)
        write_csv(run_root / "s1r3_base_height_stances.csv", stances, ergonomics)
        write_report(run_root, stances, ergonomics, selected, status, images)
        progress.update(stage="STATIC_COMPLETE", status=status, selected_seed_ids=[item["candidate_id"] for item in selected]); write_json(run_root / "s1r3_progress.json", progress)
        return candidates_payload
    finally:
        executor.close()
        for _ in range(3): app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)


def runtime_metrics(state: dict, components: dict) -> dict:
    import s1m_command_space_wholebody_qualification as s1m
    import s1n_natural_stance_true_palm_qualification as s1n
    import s1l_true_palmar_posture_qualification as s1l
    q = np.asarray(state["joint_pos_official_29"], dtype=np.float64); root = np.asarray(state["root_pos_w"], dtype=np.float64); root_R = s1n.rotation_wxyz(np.asarray(state["root_quat_wxyz"], dtype=np.float64)); box = np.asarray(state["box_state_w"], dtype=np.float64)[:3]
    q_full = s1m.compose_model_q(components["model"], components["policy_q_indices"], q[:15], q[15:])
    palms = s1m.palm_state(components["model"], components["model"].createData(), q_full, root, root_R, components["palms"], components["surface_vertices"], components["dorsal_vertices"], components["support_local"], box)
    collision = s1l.collision_audit(components["model"], components["geom"], components["geom_data"], q_full, components["body_names"], root, root_R, box)
    wrist = s1n.clearance_value(collision, lambda name: "wrist" in name or "elbow" in name); knee = s1n.clearance_value(collision, lambda name: any(token in name for token in ("knee", "pelvis", "torso", "shoulder")))
    elbows = {side: elbow_angle_deg(components["model"], components["model"].createData(), q_full, root, root_R, side) for side in ("left", "right")}
    return {"palm_error_L_deg": float(palms["left"]["palm_normal_error_deg"]), "palm_error_R_deg": float(palms["right"]["palm_normal_error_deg"]), "palm_gap_L_m": float(palms["left"]["support_gap_m"]), "palm_gap_R_m": float(palms["right"]["support_gap_m"]), "hand_z_L_m": float(palms["left"]["support_world_m"][2]), "hand_z_R_m": float(palms["right"]["support_world_m"][2]), "elbow_L_deg": elbows["left"], "elbow_R_deg": elbows["right"], "wrist_clearance_m": wrist, "knee_clearance_m": knee, "self_collision": bool(collision["self_collision"])}


def run_smoke(run_root: Path, video_root: Path) -> dict:
    import cv2
    from falcon_g1.verified_push_executor import PushReset, VerifiedPushExecutor
    import s1n_natural_stance_true_palm_qualification as s1n
    payload = json.loads((run_root / "s1r3_seed_candidates.json").read_text())
    top = json.loads((run_root / "s1r3_seed_ranking.json").read_text()).get("top3", [])
    if not top:
        result = {"stage": "S1R3_ZERO_UPDATE_PHYSICAL_SMOKE", "status": "NOT_STARTED_NO_ERGONOMIC_SEED", "outcomes": {}, "ppo_started": False, "training_started": False}
        write_json(run_root / "s1r3_zero_update_smoke.json", result); write_json(run_root / "s1r3_contact_smoke.json", {"status": "NOT_STARTED_NO_ZERO_UPDATE_SEEDS", "ppo_started": False}); return result
    components = s1n.load_components(); app = VerifiedPushExecutor.launch_app(enable_cameras=True); executor = VerifiedPushExecutor(run_root, render=True, camera_views=True); outcomes = {}
    try:
        executor.construct()
        for seed in top:
            qref = np.asarray(seed["q_upper_14d"], dtype=np.float64)
            state = executor.reset(PushReset(upper_q_14d=qref, standoff_m=float(seed["d_init_m"])))
            main_path, side_path = video_root / f"{seed['candidate_id']}_zero_update_main.mp4", video_root / f"{seed['candidate_id']}_zero_update_side.mp4"
            main_path.parent.mkdir(parents=True, exist_ok=True)
            writers = [cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480)) for path in (main_path, side_path)]
            if not all(writer.isOpened() for writer in writers): raise RuntimeError("S1R3_VIDEO_WRITER_OPEN_FAILED")
            telemetry = []
            try:
                for _ in range(int(round(SETTLE_S / CONTROL_DT))):
                    state = executor.step((0., 0., 0.), qref, base_height_command=float(seed["base_height_command_m"]), waist_dofs_command=(0., 0., 0.), stand_command=STAND_COMMAND)
                    metrics = runtime_metrics(state, components)
                    row = {"time_s": float(state["time_s"]), "root_height_m": float(state["root_height"]), "root_pitch_rad": float(state["pitch"]), "base_vx_b": float(state["base_vx_b"]), "fall": bool(state["fall"]), "illegal_force_N": float(state["illegal_box_contact_force"]), "left_hand_force_N": float(state["left_box_contact_force"]), "right_hand_force_N": float(state["right_box_contact_force"]), "box_vx_B": float(state["box_vx_B"]), **metrics}
                    telemetry.append(row)
                    lines = [f"t={row['time_s']:.2f}s zero residual", f"Hcmd={seed['base_height_command_m']:.2f} d={seed['d_init_m']:.3f}", f"palm err L/R={row['palm_error_L_deg']:.1f}/{row['palm_error_R_deg']:.1f}deg elbow={row['elbow_L_deg']:.0f}/{row['elbow_R_deg']:.0f}deg", f"gap={row['palm_gap_L_m']*1000:.0f}/{row['palm_gap_R_m']*1000:.0f}mm root={row['root_height_m']:.2f}m fall={row['fall']}"]
                    writers[0].write(s1n.overlay(np.asarray(state["main_rgb"]), lines, cv2)); writers[1].write(s1n.overlay(np.asarray(state["side_rgb"]), lines, cv2))
            finally:
                for writer in writers: writer.release()
            palm = np.asarray([max(row["palm_error_L_deg"], row["palm_error_R_deg"]) for row in telemetry]); hand_heights = np.asarray([[row["hand_z_L_m"], row["hand_z_R_m"]] for row in telemetry]); reasons = []
            if any(row["fall"] for row in telemetry): reasons.append("FALL")
            if any(row["illegal_force_N"] > ILLEGAL_CONTACT_N for row in telemetry): reasons.append("ILLEGAL_CONTACT")
            if float(np.percentile(palm, 95)) > 20.: reasons.append("PALM_ERROR_P95_OVER_20DEG")
            if any(max(row["elbow_L_deg"], row["elbow_R_deg"]) > 145. for row in telemetry): reasons.append("ELBOW_OVER_145DEG")
            if float(np.max(hand_heights) - np.min(hand_heights[:1])) > .08 or float(np.max(hand_heights)) > .80: reasons.append("HAND_RAISE")
            if any(row["self_collision"] for row in telemetry): reasons.append("SELF_COLLISION")
            if any(row["left_hand_force_N"] > HAND_CONTACT_N or row["right_hand_force_N"] > HAND_CONTACT_N for row in telemetry): reasons.append("UNEXPECTED_HAND_CONTACT")
            outcomes[seed["candidate_id"]] = {"status": "ERGO_SEED_PASS" if not reasons else "ERGO_SEED_FAIL", "seed": seed, "hard_gate_reasons": reasons, "palm_error_p95_deg": float(np.percentile(palm, 95)), "telemetry": telemetry, "videos": {"main": str(main_path), "side": str(side_path)}}
    finally:
        executor.close()
        for _ in range(3): app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)
    passed = [key for key, item in outcomes.items() if item["status"] == "ERGO_SEED_PASS"]
    result = {"stage": "S1R3_ZERO_UPDATE_PHYSICAL_SMOKE", "status": "ERGO_SEED_PASS" if passed else "NO_ERGO_SEED_PASS", "outcomes": outcomes, "passed_seed_ids": passed, "upper_residual": "exactly_zero; q_target=q_ref", "lower": "official_frozen", "ppo_started": False, "training_started": False}
    write_json(run_root / "s1r3_zero_update_smoke.json", result)
    write_json(run_root / "s1r3_contact_smoke.json", {"stage": "S1R3_CONTACT_SMOKE", "status": "PENDING_IMPLEMENTATION_AND_AUTHORIZATION" if len(passed) >= 2 else "NOT_STARTED_Fewer_than_two_ERGO_SEED_PASS", "eligible_seed_ids": passed, "ppo_started": False, "training_started": False})
    return result


def render_existing(run_root: Path, image_root: Path) -> dict:
    """Render evidence from persisted static results; it never launches Isaac."""
    import s1n_natural_stance_true_palm_qualification as s1n
    payload_path, ranking_path = run_root / "s1r3_seed_candidates.json", run_root / "s1r3_seed_ranking.json"
    payload = json.loads(payload_path.read_text())
    ranking = json.loads(ranking_path.read_text())
    by_id = {item["candidate_id"]: item for item in payload["ergonomic_candidates"]}
    selected = [by_id[item] for item in payload.get("top_seed_ids", []) if item in by_id]
    visualized = selected or sorted(payload["ergonomic_candidates"], key=rank_key)[:3]
    images = overlay_images(visualized, payload["stances"], image_root, s1n.load_components())
    payload["images"] = images
    payload["visualized_candidate_ids"] = [item["candidate_id"] for item in visualized]
    ranking["visualized_candidate_ids"] = payload["visualized_candidate_ids"]
    write_json(payload_path, payload); write_json(ranking_path, ranking)
    write_report(run_root, payload["stances"], payload["ergonomic_candidates"], selected, payload["status"], images)
    return {"status": payload["status"], "visualized_candidate_ids": payload["visualized_candidate_ids"], "images": images}


def main() -> int:
    parser = argparse.ArgumentParser(); parser.add_argument("--mode", choices=("static", "smoke", "render-existing"), required=True); parser.add_argument("--run-root", type=Path, required=True); parser.add_argument("--image-root", type=Path); parser.add_argument("--video-root", type=Path)
    args = parser.parse_args(); run_root = args.run_root.resolve(); image_root = (args.image_root or run_root / "images").resolve(); video_root = (args.video_root or run_root / "videos").resolve(); run_root.mkdir(parents=True, exist_ok=True)
    try:
        result = run_static(run_root, image_root) if args.mode == "static" else (run_smoke(run_root, video_root) if args.mode == "smoke" else render_existing(run_root, image_root))
        print(f"S1R3_STATUS={result['status']}"); print(f"RUN_ROOT={run_root}"); return 0
    except BaseException as error:
        write_json(run_root / "s1r3_exception.json", {"exception_type": type(error).__name__, "exception": repr(error), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
