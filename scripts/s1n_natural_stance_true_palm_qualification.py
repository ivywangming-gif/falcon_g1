#!/usr/bin/env python3
"""S1N frozen-lower natural-stance true-palm pre-push qualification.

This is deliberately a zero-learning gate.  The official FALCON ONNX owns all
lower-body actions during a two-second zero-command stand settle.  The measured
settled root, legs, and feet are then treated as the stance for a bounded
upper-14D PALMAR_FACE solve.  Physical replay is separate and stops at a
10-mm precontact hold; it never acquires contact or commands a push.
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
RUNS = REPO.parent / "runs"
VIDEOS = REPO.parent / "videos"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
OFFICIAL_ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
OFFICIAL_ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"

S1N_STANDOFFS_M = (0.285, 0.325, 0.365, 0.405)
S1N_CONTACT_HEIGHTS_M = (0.72, 0.75, 0.78)
SETTLE_S = 2.0
TRANSITION_S = 1.0
PRECONTACT_HOLD_S = 1.0
CONTROL_DT = 0.020
STAND_COMMAND = 0.0
DEFAULT_BASE_HEIGHT_M = 0.75
PRECONTACT_GAP_M = 0.010
HAND_CONTACT_N = 0.25
ILLEGAL_CONTACT_N = 5.0
FOOT_CONTACT_N = 5.0
LAST_SETTLE_S = 0.5
SETTLE_MAX_BASE_SPEED_MPS = 0.15
SETTLE_MAX_ROOT_DRIFT_M = 0.025
SETTLE_MAX_FOOT_DRIFT_M = 0.020
SETTLE_MIN_SUPPORT_FRACTION = 0.90
STATIC_CLEARANCE_M = 0.005

for path in (REPO / "src", REPO / "scripts", FALCON):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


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
    if isinstance(value, (str, bool)) or value is None:
        return value
    return str(value)


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_stand_command_contract(run_root: Path) -> dict:
    """Record the resolved native command frame and the stand-mode evidence."""
    from falcon_g1.cp1_policy import HISTORY_LENGTH, OBSERVATION_DIMS, OBSERVATION_ORDER, SINGLE_FRAME_DIM

    offsets = {}
    cursor = 0
    for name in OBSERVATION_ORDER:
        width = int(OBSERVATION_DIMS[name])
        offsets[name] = [cursor, cursor + width]
        cursor += width
    if cursor != SINGLE_FRAME_DIM or HISTORY_LENGTH != 5:
        raise RuntimeError("S1N_OFFICIAL_OBSERVATION_FRAME_CONTRACT_INVALID")
    falcon_env = FALCON / "humanoidverse/envs/decoupled_locomotion/decoupled_locomotion_stand_height_waist_wbc_ma.py"
    executor = REPO / "src/falcon_g1/verified_push_executor.py"
    config = FALCON / "sim2real/config/g1/g1_29dof_falcon.yaml"
    payload = {
        "status": "PASS",
        "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": sha256(OFFICIAL_ONNX),
        "resolved_command": {
            "command_lin_vel": [0.0, 0.0], "command_ang_vel": 0.0,
            "command_stand": STAND_COMMAND, "command_base_height": DEFAULT_BASE_HEIGHT_M,
            "command_waist_dofs": [0.0, 0.0, 0.0], "ref_upper_dof_pos": "official_default_neutral_14d",
        },
        "observation_order": list(OBSERVATION_ORDER), "observation_offsets": offsets,
        "semantics": {
            "command_stand_zero": "native standing/stance mode; the official training environment gates velocity by command_stand and samples base-height variation only through (1-command_stand)",
            "lower_target_source": "official ONNX lower action only; no external lower joint target or lower-body IK",
            "upper_target_source": "explicit neutral/upper-only IK reference through ref_upper_dof_pos",
        },
        "source_evidence": {
            "official_environment": str(falcon_env),
            "official_sim2real_config": str(config),
            "verified_executor": str(executor),
            "official_env_lines": [163, 192, 297],
            "executor_frame_fields_lines": [360, 378],
        },
    }
    atomic_json(run_root / "stand_command_contract.json", payload)
    return payload


def smoothstep(value: float) -> float:
    value = max(0.0, min(1.0, float(value)))
    return 3.0 * value * value - 2.0 * value * value * value


def candidate_id(d_init: float, height: float) -> str:
    return f"S1N_D{d_init:.3f}_Z{height:.2f}".replace(".", "p")


def stance_id(d_init: float) -> str:
    return f"S1N_D{d_init:.3f}".replace(".", "p")


def rotation_wxyz(quaternion: np.ndarray) -> np.ndarray:
    from falcon_g1.verified_push_executor import rotation_wxyz as implementation

    return implementation(np.asarray(quaternion, dtype=np.float64))


def foot_positions(state: dict) -> dict:
    positions = np.asarray(state["body_pos_w"], dtype=np.float64)
    indices = state["foot_body_indices"]
    return {side: positions[int(indices[side])].copy() for side in ("left", "right")}


def pelvis_pose(state: dict, executor) -> dict:
    index = executor.robot.body_names.index("pelvis")
    return {
        "position_w_m": np.asarray(state["body_pos_w"], dtype=np.float64)[index],
        "quaternion_wxyz": np.asarray(state["body_quat_wxyz"], dtype=np.float64)[index],
    }


def no_contact(state: dict) -> bool:
    return bool(
        float(state["left_box_contact_force"]) <= HAND_CONTACT_N
        and float(state["right_box_contact_force"]) <= HAND_CONTACT_N
        and float(state["illegal_box_contact_force"]) <= ILLEGAL_CONTACT_N
    )


def compact_state(state: dict, executor) -> dict:
    return {
        "time_s": float(state["time_s"]),
        "root_position_w_m": np.asarray(state["root_pos_w"], dtype=np.float64),
        "root_quaternion_wxyz": np.asarray(state["root_quat_wxyz"], dtype=np.float64),
        "root_rpy_rad": [float(state["roll"]), float(state["pitch"]), float(state["yaw"])],
        "root_height_m": float(state["root_height"]),
        "base_velocity_body_mps": [float(state["base_vx_b"]), float(state["base_vy_b"]), float(state["base_wz_b"])],
        "pelvis_pose": pelvis_pose(state, executor),
        "feet_world_m": foot_positions(state),
        "q_lower_15d": np.asarray(state["joint_pos_official_29"], dtype=np.float64)[:15],
        "q_upper_14d": np.asarray(state["joint_pos_official_29"], dtype=np.float64)[15:],
        "box_state_w": np.asarray(state["box_state_w"], dtype=np.float64),
        "actual_d_m": float(state["standoff_m"]),
        "left_hand_box_force_N": float(state["left_box_contact_force"]),
        "right_hand_box_force_N": float(state["right_box_contact_force"]),
        "illegal_box_force_N": float(state["illegal_box_contact_force"]),
        "illegal_box_link": str(state["illegal_box_link"]),
        "left_foot_force_N": float(state["left_foot_contact_force"]),
        "right_foot_force_N": float(state["right_foot_contact_force"]),
        "fall": bool(state["fall"]),
    }


def settle(executor, d_init: float) -> tuple[dict, dict, list[dict]]:
    """Replay the only permitted natural-stance phase for one initial d."""
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    from falcon_g1.verified_push_executor import PushReset

    initial = executor.reset(PushReset(upper_q_14d=DEFAULT_JOINT_POS[15:].copy(), standoff_m=d_init))
    rows = []
    controls = int(round(SETTLE_S / CONTROL_DT))
    for _ in range(controls):
        state = executor.step(
            (0.0, 0.0, 0.0),
            DEFAULT_JOINT_POS[15:].copy(),
            base_height_command=DEFAULT_BASE_HEIGHT_M,
            waist_dofs_command=(0.0, 0.0, 0.0),
            stand_command=STAND_COMMAND,
        )
        rows.append(compact_state(state, executor))
    final = state
    tail = rows[-int(round(LAST_SETTLE_S / CONTROL_DT)):]
    initial_feet = foot_positions(initial)
    final_feet = foot_positions(final)
    final_foot_displacement = {
        side: float(np.linalg.norm(final_feet[side] - initial_feet[side])) for side in ("left", "right")
    }
    root_tail = np.asarray([item["root_position_w_m"] for item in tail], dtype=np.float64)
    foot_tail = {
        side: np.asarray([item["feet_world_m"][side] for item in tail], dtype=np.float64)
        for side in ("left", "right")
    }
    base_speeds = np.asarray([
        math.hypot(item["base_velocity_body_mps"][0], item["base_velocity_body_mps"][1]) for item in tail
    ], dtype=np.float64)
    support_fraction = float(np.mean([
        item["left_foot_force_N"] >= FOOT_CONTACT_N and item["right_foot_force_N"] >= FOOT_CONTACT_N
        for item in tail
    ]))
    max_root_tail_drift = float(np.max(np.linalg.norm(root_tail - root_tail[0], axis=1)))
    max_foot_tail_drift = float(max(
        np.max(np.linalg.norm(foot_tail[side] - foot_tail[side][0], axis=1)) for side in ("left", "right")
    ))
    reasons = []
    if any(item["fall"] for item in rows):
        reasons.append("FALL_DURING_SETTLE")
    if any(
        item["left_hand_box_force_N"] > HAND_CONTACT_N
        or item["right_hand_box_force_N"] > HAND_CONTACT_N
        or item["illegal_box_force_N"] > ILLEGAL_CONTACT_N
        for item in rows
    ):
        reasons.append("ROBOT_BOX_CONTACT_DURING_SETTLE")
    if float(np.max(base_speeds)) > SETTLE_MAX_BASE_SPEED_MPS:
        reasons.append("SUSTAINED_BASE_DRIFT")
    if max_root_tail_drift > SETTLE_MAX_ROOT_DRIFT_M:
        reasons.append("ROOT_NOT_SETTLED")
    if max_foot_tail_drift > SETTLE_MAX_FOOT_DRIFT_M:
        reasons.append("FEET_NOT_SETTLED")
    if support_fraction < SETTLE_MIN_SUPPORT_FRACTION:
        reasons.append("BILATERAL_FOOT_SUPPORT_INSUFFICIENT")
    summary = {
        "stage": "S1N_NATURAL_STAND_SETTLE",
        "d_init_m": d_init,
        "duration_s": SETTLE_S,
        "command_contract": {
            "linear_velocity": [0.0, 0.0], "angular_velocity": 0.0,
            "stand_command": STAND_COMMAND, "base_height_command_m": DEFAULT_BASE_HEIGHT_M,
            "waist_dofs_command_rad": [0.0, 0.0, 0.0],
            "upper_target": "official_default_neutral",
        },
        "initial": compact_state(initial, executor),
        "settled": compact_state(final, executor),
        "final_foot_displacement_m": final_foot_displacement,
        "last_0p5s": {
            "base_speed_max_mps": float(np.max(base_speeds)),
            "base_speed_median_mps": float(np.median(base_speeds)),
            "root_position_drift_max_m": max_root_tail_drift,
            "foot_position_drift_max_m": max_foot_tail_drift,
            "bilateral_support_fraction": support_fraction,
        },
        "gate_thresholds": {
            "base_speed_max_mps": SETTLE_MAX_BASE_SPEED_MPS,
            "root_position_drift_max_m": SETTLE_MAX_ROOT_DRIFT_M,
            "foot_position_drift_max_m": SETTLE_MAX_FOOT_DRIFT_M,
            "bilateral_support_fraction_min": SETTLE_MIN_SUPPORT_FRACTION,
        },
        "settle_pass": not reasons,
        "settle_gate_reasons": reasons,
        "trajectory": rows,
    }
    return summary, compact_state(final, executor), rows


def static_candidate(candidate: dict, stance: dict, components: dict) -> dict:
    """Solve exactly one true-palmar target on a measured natural stance."""
    import s1m_command_space_wholebody_qualification as s1m

    q_lower = np.asarray(stance["q_lower_15d"], dtype=np.float64)
    q_upper_prior = np.asarray(stance["q_upper_14d"], dtype=np.float64)
    root_pos = np.asarray(stance["root_position_w_m"], dtype=np.float64)
    root_R = rotation_wxyz(np.asarray(stance["root_quaternion_wxyz"], dtype=np.float64))
    box_center = np.asarray(stance["box_state_w"], dtype=np.float64)[:3]
    upper_q, solve = s1m.solve_upper(
        components["model"], components["model"].createData(), q_lower, q_upper_prior, q_upper_prior,
        root_pos, root_R, box_center, float(candidate["z_contact_m"]), components["palms"],
        components["support_local"], components["upper_names"], components["policy_q_indices"], 0.40,
    )
    q_full = s1m.compose_model_q(components["model"], components["policy_q_indices"], q_lower, upper_q)
    static = s1m.evaluate_static(
        candidate, q_full, root_pos, root_R, box_center, q_lower,
        {"indices": {"left": "left_ankle_roll_link", "right": "right_ankle_roll_link"}, "positions": stance["feet_world_m"]},
        components["palms"], components["surface_vertices"], components["dorsal_vertices"], components["support_local"],
        components["model"], components["model"].createData(), components["geom"], components["geom_data"],
        components["body_names"], solve,
    )
    static["q_upper_14d"] = upper_q
    static["candidate_id"] = candidate["candidate_id"]
    static["settled_stance_id"] = candidate["stance_id"]
    static["z_contact_m"] = float(candidate["z_contact_m"])
    static["d_init_m"] = float(candidate["d_init_m"])
    return static


def clearance_value(collision: dict, predicate) -> float:
    values = [float(item["signed_distance_m"]) for name, item in collision["per_link_box_clearance"].items() if predicate(name)]
    return float(min(values)) if values else float("inf")


def enrich_settle_clearance(settle_payload: dict, components: dict) -> dict:
    """Recompute robot-box minimum clearance on the recorded physical frames."""
    import s1l_true_palmar_posture_qualification as s1l
    import s1m_command_space_wholebody_qualification as s1m

    trajectory = settle_payload["trajectory"]
    minimum = {"all": math.inf, "nonhand": math.inf, "link": "", "time_s": math.nan}
    for sample in trajectory:
        q = s1m.compose_model_q(
            components["model"], components["policy_q_indices"],
            np.asarray(sample["q_lower_15d"], dtype=np.float64), np.asarray(sample["q_upper_14d"], dtype=np.float64),
        )
        root_pos = np.asarray(sample["root_position_w_m"], dtype=np.float64)
        root_R = rotation_wxyz(np.asarray(sample["root_quaternion_wxyz"], dtype=np.float64))
        box_center = np.asarray(sample["box_state_w"], dtype=np.float64)[:3]
        collision = s1l.collision_audit(
            components["model"], components["geom"], components["geom_data"], q,
            components["body_names"], root_pos, root_R, box_center,
        )
        records = collision["per_link_box_clearance"]
        if not records:
            continue
        link, item = min(records.items(), key=lambda pair: float(pair[1]["signed_distance_m"]))
        all_value = float(item["signed_distance_m"])
        nonhand_values = [float(value["signed_distance_m"]) for value in records.values() if value["group"] != "hand_full"]
        nonhand_value = min(nonhand_values) if nonhand_values else math.inf
        if all_value < minimum["all"]:
            minimum.update(all=all_value, link=link, time_s=float(sample["time_s"]))
        minimum["nonhand"] = min(minimum["nonhand"], nonhand_value)
    settle_payload["trajectory_geometry"] = {
        "method": "existing S1L/S1M audited collision geometry replayed on every recorded 50-Hz S1N settle frame",
        "minimum_robot_box_clearance_m": minimum["all"],
        "minimum_nonhand_box_clearance_m": minimum["nonhand"],
        "minimum_clearance_link": minimum["link"],
        "minimum_clearance_time_s": minimum["time_s"],
    }
    return settle_payload


def rank_key(row: dict):
    static = row["static"]
    collision = static["collision"]
    wrist = clearance_value(collision, lambda name: "wrist" in name or "elbow" in name)
    knee = clearance_value(collision, lambda name: any(part in name for part in ("knee", "pelvis", "torso", "shoulder")))
    return (
        not bool(static["static_hard_gate_pass"]), -wrist, -knee,
        float(static["palm_normal_max_error_deg"]), -float(static["joint_limits_pass"]),
    )


def visual_rows(rows: list[dict]) -> list[dict]:
    passing = [row for row in rows if row["static"] is not None and row["static"]["static_hard_gate_pass"]]
    if passing:
        return sorted(passing, key=rank_key)[:3]
    failed = [row for row in rows if row["static"] is not None]
    return sorted(failed, key=lambda row: (
        len(row["static"]["hard_gate_reasons"]),
        float(row["static"]["palm_normal_max_error_deg"]),
        float(row["static"]["support_gap_max_m"]),
    ))[:3]


def body_frames(components: dict, q_full: np.ndarray, root_pos: np.ndarray, root_R: np.ndarray) -> dict:
    import pinocchio as pin

    data = components["model"].createData()
    pin.forwardKinematics(components["model"], data, q_full)
    pin.updateFramePlacements(components["model"], data)
    names = (
        "left_wrist_yaw_link", "right_wrist_yaw_link", "left_elbow_link", "right_elbow_link",
        "left_knee_link", "right_knee_link", "pelvis", "torso_link",
        "left_ankle_roll_link", "right_ankle_roll_link",
    )
    output = {}
    for name in names:
        if components["model"].existFrame(name):
            placement = data.oMf[components["model"].getFrameId(name)]
            output[name] = root_pos + root_R @ placement.translation
    return output


def render_static_images(rows: list[dict], image_root: Path, components: dict) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    import s1m_command_space_wholebody_qualification as s1m

    selected = visual_rows(rows)
    manifest = {}
    for rank, row in enumerate(selected, 1):
        static = row["static"]
        stance = row["stance"]
        root_pos = np.asarray(stance["root_position_w_m"], dtype=np.float64)
        root_R = rotation_wxyz(np.asarray(stance["root_quaternion_wxyz"], dtype=np.float64))
        box_center = np.asarray(stance["box_state_w"], dtype=np.float64)[:3]
        q_full = np.asarray(static["q_full_29d"], dtype=np.float64)
        fk = s1m.palm_state(
            components["model"], components["model"].createData(), q_full, root_pos, root_R,
            components["palms"], components["surface_vertices"], components["dorsal_vertices"], components["support_local"], box_center,
        )
        frames = body_frames(components, q_full, root_pos, root_R)
        collision = static["collision"]
        wrist_clearance = clearance_value(collision, lambda name: "wrist" in name or "elbow" in name)
        knee_clearance = clearance_value(collision, lambda name: any(part in name for part in ("knee", "pelvis", "torso", "shoulder")))
        destination = image_root / f"rank{rank}_{row['candidate']['candidate_id']}"
        destination.mkdir(parents=True, exist_ok=True)
        for view in ("front", "side", "overview"):
            fig, axis = plt.subplots(figsize=(10, 7), dpi=130)
            if view == "front":
                axis.add_patch(Rectangle((-.35, -.4), .70, .80, facecolor="#d9902f", alpha=.25, edgecolor="#8a4f00", linewidth=2, label="box rear face"))
                project = lambda point: (point[1], point[2]); xlabel, ylabel = "box B y (m)", "box B z (m)"
            elif view == "side":
                axis.axvline(-.70, color="#8a4f00", linewidth=3, label="box rear plane")
                axis.axvspan(-.70, -.54, color="#d9902f", alpha=.12, label="box interior")
                project = lambda point: (point[0], point[2]); xlabel, ylabel = "box B x (m)", "box B z (m)"
            else:
                project = lambda point: (point[0], point[1]); xlabel, ylabel = "world x (m)", "world y (m)"
                axis.add_patch(Rectangle((box_center[0] - .70, box_center[1] - .35), 1.40, .70, facecolor="#d9902f", alpha=.25, edgecolor="#8a4f00", linewidth=2, label="box footprint"))
            for side, color in (("left", "#d62728"), ("right", "#2ca02c")):
                item = fk[side]
                surface = np.asarray(item["surface_B"], dtype=np.float64)
                dorsal = np.asarray(item["dorsal_B"], dtype=np.float64)
                if view == "overview":
                    surface_world = surface + box_center
                    dorsal_world = dorsal + box_center
                    x, y = project(surface_world.T); dx, dy = project(dorsal_world.T)
                    support = np.asarray(item["support_world_m"], dtype=np.float64)
                else:
                    x, y = project(surface.T); dx, dy = project(dorsal.T)
                    support = np.asarray(item["support_B"], dtype=np.float64)
                axis.scatter(dx, dy, s=2, alpha=.08, color="#202020", label=f"{side} dorsum")
                axis.scatter(x, y, s=9, color=color, label=f"{side} PALMAR_FACE")
                sx, sy = project(support)
                if view == "side":
                    normal = np.asarray(item["palm_normal_world"], dtype=np.float64)
                    axis.arrow(sx, sy, normal[0] * .12, normal[2] * .12, color=color, width=.0025, head_width=.017, label=f"{side} palm normal")
                    axis.arrow(sx, sy, .12, 0.0, color="#1555d6", width=.0025, head_width=.017, label="box inward +X")
                elif view == "front":
                    axis.text(sx, sy + .06, f"{side} palm", color=color, fontsize=7)
            for name, position in frames.items():
                point = np.asarray(position, dtype=np.float64)
                shown = point if view == "overview" else point - box_center
                x, y = project(shown)
                if "wrist" in name or "elbow" in name:
                    axis.scatter([x], [y], marker="x", s=55, color="#ff8c00", label="wrist / forearm")
                elif "knee" in name:
                    axis.scatter([x], [y], marker="s", s=32, color="#7b3294", label="knee")
                elif name == "pelvis":
                    axis.scatter([x], [y], marker="D", s=34, color="#222222", label="pelvis")
                elif name == "torso_link":
                    axis.scatter([x], [y], marker="o", s=28, color="#555555", label="torso")
            for side, foot in stance["feet_world_m"].items():
                point = np.asarray(foot, dtype=np.float64)
                shown = point if view == "overview" else point - box_center
                fx, fy = project(shown)
                axis.scatter([fx], [fy], marker="^", s=58, color="#0b5ea8", label=f"{side} settled foot")
            if view == "overview":
                axis.scatter([root_pos[0]], [root_pos[1]], marker="o", s=38, color="#222222", label="settled pelvis/root")
            axis.set_xlabel(xlabel); axis.set_ylabel(ylabel); axis.set_aspect("equal", adjustable="box"); axis.grid(alpha=.25)
            axis.set_title(
                f"S1N rank {rank} {row['candidate']['candidate_id']} true PALMAR_FACE\n"
                f"wrist/forearm clearance={wrist_clearance * 1000:.1f} mm, knee/body clearance={knee_clearance * 1000:.1f} mm, "
                f"normal={static['palm_normal_max_error_deg']:.2f} deg"
            )
            handles, labels = axis.get_legend_handles_labels(); unique = dict(zip(labels, handles))
            axis.legend(unique.values(), unique.keys(), fontsize=7, ncol=2, loc="upper left")
            axis.text(
                .01, .01,
                "red/green: calibrated PALMAR_FACE | black: dorsum | orange: wrist/forearm | purple: knee | blue: settled feet\n"
                "official FALCON natural stance; upper-only IK; no contact, push, PPO, or lower-body IK",
                transform=axis.transAxes, fontsize=7, va="bottom", bbox={"facecolor": "white", "alpha": .88, "edgecolor": "#555"},
            )
            path = destination / f"{view}.png"
            fig.savefig(path, bbox_inches="tight"); plt.close(fig)
            manifest.setdefault(row["candidate"]["candidate_id"], {})[view] = str(path)
    return manifest


def load_components() -> dict:
    import s1m_command_space_wholebody_qualification as s1m
    from falcon_g1.cp1_policy import OFFICIAL_POLICY_JOINT_ORDER

    palms, surface, dorsal, support, model, geom, geom_data, body_names, policy_indices = s1m.load_geometry()
    return {
        "palms": palms, "surface_vertices": surface, "dorsal_vertices": dorsal, "support_local": support,
        "model": model, "geom": geom, "geom_data": geom_data, "body_names": body_names,
        "policy_q_indices": policy_indices, "upper_names": tuple(OFFICIAL_POLICY_JOINT_ORDER[15:]),
    }


def run_static(run_root: Path, image_root: Path) -> dict:
    from falcon_g1.verified_push_executor import VerifiedPushExecutor

    if sha256(OFFICIAL_ONNX) != OFFICIAL_ONNX_SHA256:
        raise RuntimeError("S1N_OFFICIAL_ONNX_SHA_MISMATCH")
    components = load_components()
    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    executor = VerifiedPushExecutor(run_root, render=False, camera_views=False)
    rows = []
    try:
        executor.construct()
        for d_init in S1N_STANDOFFS_M:
            settle_payload, stance, _ = settle(executor, d_init)
            atomic_json(run_root / f"settled_stance_{d_init:.3f}.json", settle_payload)
            for z_contact in S1N_CONTACT_HEIGHTS_M:
                candidate = {
                    "candidate_id": candidate_id(d_init, z_contact), "stance_id": stance_id(d_init),
                    "d_init_m": d_init, "z_contact_m": z_contact,
                }
                static = None
                if settle_payload["settle_pass"]:
                    static = static_candidate(candidate, stance, components)
                rows.append({"candidate": candidate, "stance": stance, "settle": settle_payload, "static": static})
        passing = [row for row in rows if row["static"] and row["static"]["static_hard_gate_pass"]]
        images = render_static_images(rows, image_root, components)
        status = "STATIC_CANDIDATES_FOUND" if passing else "NO_NATURAL_STANCE_TRUE_PALM_POSE"
        payload = {
            "stage": "S1N_FROZEN_LOWER_NATURAL_STANCE_TRUE_PALM_QUALIFICATION",
            "S1N_STATUS": status,
            "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": sha256(OFFICIAL_ONNX),
            "official_onnx_sha256_expected": OFFICIAL_ONNX_SHA256,
            "learning": {"ppo_started": False, "training_started": False, "lower_weights_modified": False, "reward_modified": False},
            "physics": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "friction": .15, "dynamic": True, "collision": True, "attach": False, "ghost": False},
            "contract": {
                "d_definition": "reuses VerifiedPushExecutor standoff_m: actual root-to-box rear-face distance", "d_init_m": list(S1N_STANDOFFS_M),
                "stand": {"duration_s": SETTLE_S, "linear_velocity": [0.0, 0.0], "angular_velocity": 0.0, "stand_command": STAND_COMMAND, "base_height_command_m": DEFAULT_BASE_HEIGHT_M, "waist_dofs_command_rad": [0.0, 0.0, 0.0]},
                "upper_only_static": {"z_contact_m": list(S1N_CONTACT_HEIGHTS_M), "lateral_separation": "frozen nominal +/-0.18 m", "external_lower_body_ik": False, "fixed_feet_hard_constraint": False},
                "precontact": {"authorized": bool(passing), "gap_m": PRECONTACT_GAP_M, "contact_acquisition": False, "push_command": [0.0, 0.0, 0.0]},
            },
            "settle_pass_count": sum(bool(row["settle"]["settle_pass"]) for row in rows[::len(S1N_CONTACT_HEIGHTS_M)]),
            "static_pass_count": len(passing),
            "top_static_candidate_ids": [row["candidate"]["candidate_id"] for row in sorted(passing, key=rank_key)[:3]],
            "images": images,
        "top_visual_candidate_ids": [row["candidate"]["candidate_id"] for row in visual_rows(rows)],
        "candidates": rows,
        }
        atomic_json(run_root / "s1n_static_qualification.json", payload)
        write_static_csv(run_root / "s1n_static_candidates.csv", rows)
        atomic_json(run_root / "s1n_static_image_manifest.json", {"top3": images, "status": status, "physical_started": False})
        write_report(run_root, payload, {})
        return payload
    finally:
        executor.close()
        for _ in range(3):
            app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)


def run_static_from_settle(run_root: Path, image_root: Path) -> dict:
    """Finish the offline upper-only phase from already-recorded physical settles.

    Isaac application teardown can terminate the host process on this release.
    Persisting every settle before the Pinocchio solve is intentional, so this
    mode completes the exact same 12 static candidates without replaying or
    changing a single natural-stance physics trial.
    """
    if sha256(OFFICIAL_ONNX) != OFFICIAL_ONNX_SHA256:
        raise RuntimeError("S1N_OFFICIAL_ONNX_SHA_MISMATCH")
    components = load_components()
    write_stand_command_contract(run_root)
    import s1m_command_space_wholebody_qualification as s1m
    rows = []
    for d_init in S1N_STANDOFFS_M:
        path = run_root / f"settled_stance_{d_init:.3f}.json"
        if not path.is_file():
            raise RuntimeError(f"S1N_SETTLED_STANCE_MISSING:{path}")
        settle_payload = json.loads(path.read_text())
        if float(settle_payload.get("d_init_m", math.nan)) != d_init:
            raise RuntimeError(f"S1N_SETTLED_STANCE_DISTANCE_MISMATCH:{path}")
        settle_payload = enrich_settle_clearance(settle_payload, components)
        atomic_json(path, settle_payload)
        stance = settle_payload["settled"]
        for z_contact in S1N_CONTACT_HEIGHTS_M:
            candidate = {
                "candidate_id": candidate_id(d_init, z_contact), "stance_id": stance_id(d_init),
                "d_init_m": d_init, "z_contact_m": z_contact,
            }
            static = static_candidate(candidate, stance, components) if settle_payload["settle_pass"] else None
            rows.append({"candidate": candidate, "stance": stance, "settle": settle_payload, "static": static})
    passing = [row for row in rows if row["static"] and row["static"]["static_hard_gate_pass"]]
    images = render_static_images(rows, image_root, components)
    status = "STATIC_CANDIDATES_FOUND" if passing else "NO_NATURAL_STANCE_TRUE_PALM_POSE"
    payload = {
        "stage": "S1N_FROZEN_LOWER_NATURAL_STANCE_TRUE_PALM_QUALIFICATION",
        "S1N_STATUS": status,
        "static_postprocess_mode": "offline upper-only solve from recorded S1N natural-stance physics; no settle replay",
        "official_onnx": str(OFFICIAL_ONNX), "official_onnx_sha256": sha256(OFFICIAL_ONNX),
        "official_onnx_sha256_expected": OFFICIAL_ONNX_SHA256,
        "learning": {"ppo_started": False, "training_started": False, "lower_weights_modified": False, "reward_modified": False},
        "physics": {"box_dimensions_m": [1.4, .7, .8], "box_mass_kg": 5.0, "friction": .15, "dynamic": True, "collision": True, "attach": False, "ghost": False},
        "contract": {
            "d_definition": "reuses VerifiedPushExecutor standoff_m: actual root-to-box rear-face distance", "d_init_m": list(S1N_STANDOFFS_M),
            "stand": {"duration_s": SETTLE_S, "linear_velocity": [0.0, 0.0], "angular_velocity": 0.0, "stand_command": STAND_COMMAND, "base_height_command_m": DEFAULT_BASE_HEIGHT_M, "waist_dofs_command_rad": [0.0, 0.0, 0.0]},
            "upper_only_static": {"z_contact_m": list(S1N_CONTACT_HEIGHTS_M), "lateral_separation": "frozen nominal +/-0.18 m", "external_lower_body_ik": False, "fixed_feet_hard_constraint": False},
            "precontact": {"authorized": bool(passing), "gap_m": PRECONTACT_GAP_M, "contact_acquisition": False, "push_command": [0.0, 0.0, 0.0]},
        },
        "settle_pass_count": sum(bool(row["settle"]["settle_pass"]) for row in rows[::len(S1N_CONTACT_HEIGHTS_M)]),
        "static_pass_count": len(passing),
        "top_static_candidate_ids": [row["candidate"]["candidate_id"] for row in sorted(passing, key=rank_key)[:3]],
        "top_visual_candidate_ids": [row["candidate"]["candidate_id"] for row in visual_rows(rows)],
        "images": images,
        "candidates": s1m.compact(rows),
    }
    atomic_json(run_root / "s1n_static_qualification.json", payload)
    write_static_csv(run_root / "s1n_static_candidates.csv", rows)
    atomic_json(run_root / "s1n_static_image_manifest.json", {"top3": images, "status": status, "physical_started": False})
    write_report(run_root, payload, {})
    return payload


def write_static_csv(path: Path, rows: list[dict]) -> None:
    fields = ["candidate_id", "d_init_m", "z_contact_m", "settle_pass", "settled_d_m", "settle_minimum_robot_box_clearance_m", "static_hard_gate_pass", "palm_normal_max_error_deg", "wrist_forearm_clearance_m", "knee_body_clearance_m", "hard_gate_reasons"]
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for row in rows:
            static = row["static"]
            collision = static["collision"] if static else {"per_link_box_clearance": {}}
            writer.writerow({
                "candidate_id": row["candidate"]["candidate_id"], "d_init_m": row["candidate"]["d_init_m"], "z_contact_m": row["candidate"]["z_contact_m"],
                "settle_pass": row["settle"]["settle_pass"], "settled_d_m": row["stance"]["actual_d_m"],
                "settle_minimum_robot_box_clearance_m": row["settle"].get("trajectory_geometry", {}).get("minimum_robot_box_clearance_m"),
                "static_hard_gate_pass": None if static is None else static["static_hard_gate_pass"],
                "palm_normal_max_error_deg": None if static is None else static["palm_normal_max_error_deg"],
                "wrist_forearm_clearance_m": clearance_value(collision, lambda name: "wrist" in name or "elbow" in name),
                "knee_body_clearance_m": clearance_value(collision, lambda name: any(part in name for part in ("knee", "pelvis", "torso", "shoulder"))),
                "hard_gate_reasons": "" if static is None else ";".join(static["hard_gate_reasons"]),
            })


def runtime_metrics(state: dict, components: dict) -> dict:
    import s1m_command_space_wholebody_qualification as s1m
    import s1l_true_palmar_posture_qualification as s1l

    q = np.asarray(state["joint_pos_official_29"], dtype=np.float64)
    root_pos = np.asarray(state["root_pos_w"], dtype=np.float64)
    root_R = rotation_wxyz(np.asarray(state["root_quat_wxyz"], dtype=np.float64))
    box_state = np.asarray(state["box_state_w"], dtype=np.float64)
    palms = s1m.palm_state(
        components["model"], components["model"].createData(), q, root_pos, root_R,
        components["palms"], components["surface_vertices"], components["dorsal_vertices"], components["support_local"], box_state[:3],
    )
    collision = s1l.collision_audit(components["model"], components["geom"], components["geom_data"], q, components["body_names"], root_pos, root_R, box_state[:3])
    wrist = clearance_value(collision, lambda name: "wrist" in name or "elbow" in name)
    knee = clearance_value(collision, lambda name: any(part in name for part in ("knee", "pelvis", "torso", "shoulder")))
    dorsal_ok = all(
        item["dorsal_bounds_B_m"]["max"][0] <= item["support_bounds_B_m"]["max"][0] + .002 for item in palms.values()
    )
    return {
        "palm_normal_error_left_deg": float(palms["left"]["palm_normal_error_deg"]),
        "palm_normal_error_right_deg": float(palms["right"]["palm_normal_error_deg"]),
        "palm_gap_left_m": float(palms["left"]["support_gap_m"]), "palm_gap_right_m": float(palms["right"]["support_gap_m"]),
        "wrist_forearm_clearance_m": wrist, "knee_body_clearance_m": knee,
        "self_collision": bool(collision["self_collision"]), "dorsal_not_leading": dorsal_ok,
    }


def overlay(image, lines: list[str], cv2):
    frame = image[:, :, :3].copy()
    layer = frame.copy(); height = 9 + 17 * len(lines)
    cv2.rectangle(layer, (4, 4), (frame.shape[1] - 4, height), (0, 0, 0), -1)
    frame = cv2.addWeighted(layer, .65, frame, .35, 0.0)
    for index, line in enumerate(lines):
        cv2.putText(frame, line, (10, 21 + 17 * index), cv2.FONT_HERSHEY_SIMPLEX, .39, (245, 245, 245), 1, cv2.LINE_AA)
    return frame


def solve_precontact_upper(stance_state: dict, height: float, components: dict) -> tuple[np.ndarray, dict]:
    """Use the same upper solver, shifted 10 mm outside the real rear plane."""
    import s1m_command_space_wholebody_qualification as s1m

    q_lower = np.asarray(stance_state["joint_pos_official_29"], dtype=np.float64)[:15]
    q_upper = np.asarray(stance_state["joint_pos_official_29"], dtype=np.float64)[15:]
    root_pos = np.asarray(stance_state["root_pos_w"], dtype=np.float64)
    root_R = rotation_wxyz(np.asarray(stance_state["root_quat_wxyz"], dtype=np.float64))
    real_box = np.asarray(stance_state["box_state_w"], dtype=np.float64)[:3]
    target_box = real_box.copy(); target_box[0] -= PRECONTACT_GAP_M
    return s1m.solve_upper(
        components["model"], components["model"].createData(), q_lower, q_upper, q_upper,
        root_pos, root_R, target_box, height, components["palms"], components["support_local"],
        components["upper_names"], components["policy_q_indices"], .40,
    )


def run_precontact(run_root: Path, video_root: Path, requested_ids: list[str]) -> dict:
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    from falcon_g1.verified_push_executor import VerifiedPushExecutor
    import cv2

    static_payload = json.loads((run_root / "s1n_static_qualification.json").read_text())
    if static_payload["S1N_STATUS"] != "STATIC_CANDIDATES_FOUND":
        raise RuntimeError("S1N_PRECONTACT_FORBIDDEN_NO_STATIC_PASS")
    eligible = {row["candidate"]["candidate_id"]: row for row in static_payload["candidates"] if row["static"] and row["static"]["static_hard_gate_pass"]}
    selected_ids = requested_ids or static_payload["top_static_candidate_ids"][:2]
    if len(selected_ids) > 2 or not selected_ids or any(item not in eligible for item in selected_ids):
        raise RuntimeError("S1N_PRECONTACT_CANDIDATE_SELECTION_INVALID")
    components = load_components()
    app = VerifiedPushExecutor.launch_app(enable_cameras=True)
    executor = VerifiedPushExecutor(run_root, render=True, camera_views=True)
    outcomes = {}
    try:
        executor.construct()
        for cid in selected_ids:
            source = eligible[cid]
            candidate = source["candidate"]
            settle_payload, _, _ = settle(executor, float(candidate["d_init_m"]))
            if not settle_payload["settle_pass"]:
                outcomes[cid] = {"status": "SETTLE_REPLAY_FAIL", "settle": settle_payload}
                continue
            replay_state = executor.state()
            precontact_q, precontact_solve = solve_precontact_upper(replay_state, float(candidate["z_contact_m"]), components)
            main_path = video_root / f"{cid}_precontact.mp4"
            side_path = video_root / f"{cid}_precontact_side.mp4"
            main_path.parent.mkdir(parents=True, exist_ok=True)
            main_writer = cv2.VideoWriter(str(main_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
            side_writer = cv2.VideoWriter(str(side_path), cv2.VideoWriter_fourcc(*"mp4v"), 50.0, (640, 480))
            if not main_writer.isOpened() or not side_writer.isOpened():
                raise RuntimeError("S1N_PRECONTACT_VIDEO_WRITER_OPEN_FAILED")
            initial_upper = DEFAULT_JOINT_POS[15:].copy()
            telemetry = []
            box_start = np.asarray(replay_state["box_state_w"], dtype=np.float64).copy()
            try:
                for stage, duration in (("ARM_TRANSITION", TRANSITION_S), ("PRECONTACT_HOLD", PRECONTACT_HOLD_S)):
                    for index in range(int(round(duration / CONTROL_DT))):
                        alpha = smoothstep((index + 1) / max(1, int(round(TRANSITION_S / CONTROL_DT)))) if stage == "ARM_TRANSITION" else 1.0
                        upper = initial_upper + alpha * (precontact_q - initial_upper)
                        state = executor.step(
                            (0.0, 0.0, 0.0), upper,
                            base_height_command=DEFAULT_BASE_HEIGHT_M, waist_dofs_command=(0.0, 0.0, 0.0), stand_command=STAND_COMMAND,
                        )
                        metric = runtime_metrics(state, components)
                        row = {
                            "time_s": float(state["time_s"]), "stage": stage, "initial_d_m": float(candidate["d_init_m"]),
                            "settled_d_m": float(settle_payload["settled"]["actual_d_m"]), "root_pitch_rad": float(state["pitch"]),
                            "root_height_m": float(state["root_height"]), "base_vx_b": float(state["base_vx_b"]),
                            "left_hand_force_N": float(state["left_box_contact_force"]), "right_hand_force_N": float(state["right_box_contact_force"]),
                            "illegal_force_N": float(state["illegal_box_contact_force"]), "illegal_link": str(state["illegal_box_link"]), "fall": bool(state["fall"]),
                            "box_vx_B": float(state["box_vx_B"]), "box_x_m": float(state["box_x"]), **metric,
                        }
                        telemetry.append(row)
                        lines = [
                            f"t={row['time_s']:.2f}s {stage}", f"d init/settled={row['initial_d_m']:.3f}/{row['settled_d_m']:.3f} m",
                            f"palm normal L/R={row['palm_normal_error_left_deg']:.1f}/{row['palm_normal_error_right_deg']:.1f} deg",
                            f"wrist={row['wrist_forearm_clearance_m']*1000:.1f}mm knee={row['knee_body_clearance_m']*1000:.1f}mm",
                            f"root pitch={math.degrees(row['root_pitch_rad']):+.1f}deg illegal={row['illegal_force_N']:.1f}N",
                        ]
                        main_writer.write(overlay(np.asarray(state["main_rgb"]), lines, cv2))
                        side_writer.write(overlay(np.asarray(state["side_rgb"]), lines, cv2))
            finally:
                main_writer.release(); side_writer.release()
            hold = [row for row in telemetry if row["stage"] == "PRECONTACT_HOLD"]
            reasons = []
            if any(row["fall"] for row in telemetry): reasons.append("FALL")
            if any(row["left_hand_force_N"] > HAND_CONTACT_N or row["right_hand_force_N"] > HAND_CONTACT_N for row in telemetry): reasons.append("HAND_CONTACT_BEFORE_AUTHORIZATION")
            if any(row["illegal_force_N"] > ILLEGAL_CONTACT_N for row in telemetry): reasons.append("ILLEGAL_NONHAND_CONTACT")
            if any(row["wrist_forearm_clearance_m"] < STATIC_CLEARANCE_M for row in telemetry): reasons.append("WRIST_FOREARM_CLEARANCE")
            if any(row["knee_body_clearance_m"] < STATIC_CLEARANCE_M for row in telemetry): reasons.append("KNEE_BODY_CLEARANCE")
            if any(row["palm_normal_error_left_deg"] > 15.0 or row["palm_normal_error_right_deg"] > 15.0 for row in hold): reasons.append("PALM_NORMAL")
            if any(not row["dorsal_not_leading"] for row in telemetry): reasons.append("DORSAL_SURFACE_LEADING")
            if any(row["self_collision"] for row in telemetry): reasons.append("SELF_COLLISION")
            if max(abs(row["box_vx_B"]) for row in telemetry) > .02 or abs(telemetry[-1]["box_x_m"] - float(box_start[0])) > .005: reasons.append("BOX_MOVED")
            output = {
                "status": "PRECONTACT_PASS" if not reasons else "PRECONTACT_FAIL", "candidate": candidate,
                "settle": settle_payload, "precontact_upper_q_14d": precontact_q, "precontact_solve": precontact_solve,
                "precontact_gap_target_m": PRECONTACT_GAP_M, "hard_gate_reasons": reasons,
                "telemetry": telemetry, "videos": {"main": str(main_path), "side": str(side_path)},
            }
            atomic_json(run_root / f"{cid}_precontact.json", output)
            write_precontact_csv(run_root / f"{cid}_precontact.csv", telemetry)
            outcomes[cid] = output
        any_pass = any(item["status"] == "PRECONTACT_PASS" for item in outcomes.values())
        result = {"S1N_STATUS": "NATURAL_TRUE_PALM_PRECONTACT_FOUND" if any_pass else "STATIC_POSE_FOUND_DYNAMIC_PRECONTACT_FAIL", "physical_candidates": outcomes}
        atomic_json(run_root / "s1n_precontact_results.json", result)
        write_report(run_root, static_payload, result)
        return result
    finally:
        executor.close()
        for _ in range(3):
            app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)


def write_precontact_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def write_report(run_root: Path, static_payload: dict, physical: dict) -> None:
    status = physical.get("S1N_STATUS", static_payload["S1N_STATUS"])
    lines = [
        "# S1N Frozen-Lower Natural-Stance True-Palm Qualification", "",
        f"`S1N_STATUS={status}`", "",
        "Official FALCON lower weights remained frozen. This stage used only zero-velocity native stand mode, upper-only calibrated PALMAR_FACE IK, and the existing collision thresholds. PPO, reward changes, lower-body IK, contact acquisition, and pushing were not used.", "",
        "## Static Natural Stance", "",
        f"Settled stances passing their last-0.5-s stability gate: `{static_payload['settle_pass_count']}/4`. True-palm static candidates passing every hard gate: `{static_payload['static_pass_count']}/12`.",
    ]
    for row in static_payload["candidates"][::len(S1N_CONTACT_HEIGHTS_M)]:
        settle = row["settle"]
        lines.append(
            f"- settle `{row['candidate']['stance_id']}` d_init={row['candidate']['d_init_m']:.3f} m -> "
            f"d_final={row['stance']['actual_d_m']:.3f} m; pass={bool(settle['settle_pass'])}; "
            f"reasons=`{','.join(settle['settle_gate_reasons']) or 'none'}`; "
            f"root_tail_drift={settle['last_0p5s']['root_position_drift_max_m'] * 1000:.1f} mm; "
            f"feet_tail_drift={settle['last_0p5s']['foot_position_drift_max_m'] * 1000:.1f} mm."
        )
    lines += ["", "## Candidate Gate Results", ""]
    for row in static_payload["candidates"]:
        candidate = row["candidate"]
        static = row["static"]
        if static is None:
            reasons = ",".join(row["settle"]["settle_gate_reasons"]) or "SETTLE_REJECTED"
            lines.append(
                f"- `{candidate['candidate_id']}`: rejected before upper IK; "
                f"settle reasons=`{reasons}`."
            )
            continue
        lines.append(
            f"- `{candidate['candidate_id']}`: pass={bool(static['static_hard_gate_pass'])}; "
            f"normal={static['palm_normal_max_error_deg']:.2f} deg; "
            f"rear gap=[{static['support_gap_min_m'] * 1000:.1f},{static['support_gap_max_m'] * 1000:.1f}] mm; "
            f"reasons=`{','.join(static['hard_gate_reasons']) or 'none'}`."
        )
    for cid in static_payload.get("top_static_candidate_ids", []):
        row = next(item for item in static_payload["candidates"] if item["candidate"]["candidate_id"] == cid)
        static = row["static"]; collision = static["collision"]
        wrist = clearance_value(collision, lambda name: "wrist" in name or "elbow" in name)
        knee = clearance_value(collision, lambda name: any(part in name for part in ("knee", "pelvis", "torso", "shoulder")))
        lines.append(f"- `{cid}`: d_init={row['candidate']['d_init_m']:.3f} m, settled d={row['stance']['actual_d_m']:.3f} m, z={row['candidate']['z_contact_m']:.2f} m, wrist={wrist * 1000:.1f} mm, knee/body={knee * 1000:.1f} mm, normal={static['palm_normal_max_error_deg']:.2f} deg.")
        for view, path in static_payload.get("images", {}).get(cid, {}).items():
            lines.append(f"  - {view}: `{path}`")
    if not static_payload.get("top_static_candidate_ids"):
        failed = [next(item for item in static_payload["candidates"] if item["candidate"]["candidate_id"] == cid) for cid in static_payload.get("top_visual_candidate_ids", [])]
        lines += ["", "No static candidate passed. Closest valid-settled candidates:"]
        for row in failed:
            static = row["static"]; collision = static["collision"]
            wrist = clearance_value(collision, lambda name: "wrist" in name or "elbow" in name)
            knee = clearance_value(collision, lambda name: any(part in name for part in ("knee", "pelvis", "torso", "shoulder")))
            lines.append(
                f"- `{row['candidate']['candidate_id']}`: d_final={row['stance']['actual_d_m']:.3f} m, "
                f"z={row['candidate']['z_contact_m']:.2f} m, normal={static['palm_normal_max_error_deg']:.2f} deg, "
                f"rear gap=[{static['support_gap_min_m'] * 1000:.1f},{static['support_gap_max_m'] * 1000:.1f}] mm, "
                f"wrist={wrist * 1000:.1f} mm, knee/body={knee * 1000:.1f} mm, "
                f"reasons=`{','.join(static['hard_gate_reasons'])}`."
            )
            for view, path in static_payload.get("images", {}).get(row["candidate"]["candidate_id"], {}).items():
                lines.append(f"  - {view}: `{path}`")
    if "physical_candidates" not in physical:
        lines += ["", "No physical precontact replay was started by static mode. Only static passes may be replayed, and each replay stops at a 10-mm outside-rear-face hold."]
    else:
        lines += ["", "## Physical Precontact"]
        for cid, result in physical["physical_candidates"].items():
            lines.append(f"- `{cid}`: `{result['status']}`; reasons=`{','.join(result.get('hard_gate_reasons', [])) or 'none'}`.")
            for view, path in result.get("videos", {}).items(): lines.append(f"  - {view}: `{path}`")
        lines += ["", "The replay did not acquire hand contact or command a push. Further contact and velocity tests remain user-gated."]
    (run_root / "s1n_report.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("static", "static-from-settle", "precontact"), required=True)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--image-root", type=Path)
    parser.add_argument("--video-root", type=Path)
    parser.add_argument("--candidate", action="append", default=[])
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    image_root = (args.image_root or VIDEOS / run_root.name).resolve()
    video_root = (args.video_root or VIDEOS / run_root.name).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    try:
        if args.mode == "static":
            result = run_static(run_root, image_root)
            print(f"S1N_STATUS={result['S1N_STATUS']}")
            print(f"S1N_STATIC_PASS_COUNT={result['static_pass_count']}")
            print("S1N_PHYSICAL_PRECONTACT_STARTED=NO")
        elif args.mode == "static-from-settle":
            result = run_static_from_settle(run_root, image_root)
            print(f"S1N_STATUS={result['S1N_STATUS']}")
            print(f"S1N_STATIC_PASS_COUNT={result['static_pass_count']}")
            print("S1N_PHYSICAL_PRECONTACT_STARTED=NO")
        else:
            result = run_precontact(run_root, video_root, list(args.candidate))
            print(f"S1N_STATUS={result['S1N_STATUS']}")
            print(f"S1N_PRECONTACT_COUNT={len(result['physical_candidates'])}")
        print(f"RUN_ROOT={run_root}")
        return 0
    except BaseException as exc:
        atomic_json(run_root / "s1n_exception.json", {"exception_type": type(exc).__name__, "exception": repr(exc), "traceback": traceback.format_exc()})
        raise


if __name__ == "__main__":
    raise SystemExit(main())
