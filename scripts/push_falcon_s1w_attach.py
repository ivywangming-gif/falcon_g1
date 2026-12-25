#!/usr/bin/env python3
"""S1W gate calibration and upper-only ergonomic attach-reference search.

This program deliberately separates the two equilibria introduced in S1W:
the no-contact direct-PD control is used only to calibrate that diagnostic;
the actual attach gate always calls the official lower actor at every 50-Hz
step.  No lower joint reference is synthesized or applied by this script.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import traceback
from dataclasses import dataclass
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
S1V_ROOT = REPO.parent / "runs/push_falcon_s1v_20260815_115011"
DT = 0.020
DIRECT_HOLD_S = 0.50
ATTACH_SETTLE_S = 2.0
ATTACH_RUNTIME_S = 1.0
GAP_M = 0.020
HAND_CONTACT_N = 0.25
ILLEGAL_CONTACT_N = 5.0
N_GLOBAL = 48
N_REFINE = 8
N_FALLBACK = 32

for item in (REPO / "src", REPO / "scripts", FALCON):
    if str(item) not in sys.path:
        sys.path.insert(0, str(item))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, type=Path)
    return parser.parse_args()


def clean(value):
    if isinstance(value, dict):
        return {str(key): clean(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.integer, int)) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, (bool, str)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def feet(state: dict) -> dict[str, np.ndarray]:
    body = np.asarray(state["body_pos_w"], dtype=np.float64)
    return {side: body[int(index)].copy() for side, index in state["foot_body_indices"].items()}


def compact_pose(state: dict) -> dict:
    """Persist numerical state only; camera arrays never belong in JSON."""
    return {
        "root_pos_w": np.asarray(state["root_pos_w"], dtype=np.float64),
        "root_quat_wxyz": np.asarray(state["root_quat_wxyz"], dtype=np.float64),
        "joint_pos_official_29": np.asarray(state["joint_pos_official_29"], dtype=np.float64),
        "feet_world_m": feet(state),
        "root_height_m": float(state["root_height"]),
        "roll_rad": float(state["roll"]), "pitch_rad": float(state["pitch"]),
    }


def rotation_wxyz(quat: np.ndarray) -> np.ndarray:
    from falcon_g1.verified_push_executor import rotation_wxyz as implementation
    return implementation(np.asarray(quat, dtype=np.float64))


def angle(first: np.ndarray, second: np.ndarray) -> float:
    first = np.asarray(first, dtype=np.float64); second = np.asarray(second, dtype=np.float64)
    first /= max(np.linalg.norm(first), 1.e-12); second /= max(np.linalg.norm(second), 1.e-12)
    return float(np.degrees(np.arccos(np.clip(float(first @ second), -1., 1.))))


def body_foot_slip(state: dict, start: dict[str, np.ndarray]) -> float:
    now = feet(state)
    return max(float(np.linalg.norm(now[side] - start[side])) for side in start)


def direct_pd_hold(executor, *, duration_s: float) -> dict:
    """Hold the current measured 29-D state with PD, without actor calls."""
    initial = executor.state(); start_feet = feet(initial)
    q = np.asarray(initial["joint_pos_official_29"], dtype=np.float32)
    target = executor.torch.as_tensor(
        q[executor.OFFICIAL_TO_ISAACLAB], dtype=executor.robot.data.joint_pos.dtype,
        device=executor.sim.device,
    ).unsqueeze(0)
    rows = []
    for index in range(int(round(duration_s / .005))):
        executor.robot.set_joint_position_target(target)
        executor.robot.write_data_to_sim(); executor.box.write_data_to_sim()
        executor.sim.step(render=False); executor._update_all()
        state = executor.state()
        rows.append({
            "time_s": float((index + 1) * .005), "foot_slip_m": body_foot_slip(state, start_feet),
            "root_drift_m": float(np.linalg.norm(np.asarray(state["root_pos_w"]) - np.asarray(initial["root_pos_w"]))),
            "fall": bool(state["fall"]),
        })
    return {
        "initial": compact_pose(initial), "final": compact_pose(executor.state()), "rows": rows,
        "max_foot_slip_m": max(row["foot_slip_m"] for row in rows),
        "max_root_drift_m": max(row["root_drift_m"] for row in rows),
        "fall": bool(any(row["fall"] for row in rows)),
        "actor_calls_during_hold": 0,
    }


def zero_stand(executor, *, duration_s: float, upper: np.ndarray) -> tuple[dict, list[dict]]:
    rows = []
    for _ in range(int(round(duration_s / DT))):
        state = executor.step((0., 0., 0.), upper, base_height_command=.75, waist_dofs_command=(0., 0., 0.), stand_command=0.)
        rows.append(state)
    return rows[-1], rows


def calibrate_direct_gate(executor, default_upper: np.ndarray) -> dict:
    from falcon_g1.verified_push_executor import PushReset
    # Control A: literal official stable stand snapshot, then no-policy PD.
    executor.reset(PushReset(upper_q_14d=default_upper, rear_face_x_m=4.0))
    stable, stand_rows = zero_stand(executor, duration_s=ATTACH_SETTLE_S, upper=default_upper)
    control_a = direct_pd_hold(executor, duration_s=DIRECT_HOLD_S)
    control_a["source"] = "official FALCON vx=vy=wz=0 native stand steady-state"
    control_a["official_stand_tail_max_speed_mps"] = max(
        float(np.linalg.norm((row["base_vx_b"], row["base_vy_b"]))) for row in stand_rows[-25:]
    )
    # Control B: a genuine phase of official vx=.3 gait; its PD result is
    # intentionally diagnostic only and never a FALCON stability criterion.
    executor.reset(PushReset(upper_q_14d=default_upper, rear_face_x_m=4.0))
    phase = None
    for _ in range(int(round(3.0 / DT))):
        phase = executor.step((.3, 0., 0.), default_upper, base_height_command=.75, waist_dofs_command=(0., 0., 0.), stand_command=1.)
    assert phase is not None
    control_b = direct_pd_hold(executor, duration_s=DIRECT_HOLD_S)
    control_b["source"] = "official FALCON vx=.3 recorded gait phase"
    control_a_ok = (not control_a["fall"] and control_a["max_foot_slip_m"] <= .020)
    return {
        "stage": "S1W_DIRECT_PD_GATE_CALIBRATION",
        "control_A_true_static_stand": control_a,
        "control_B_gait_phase_diagnostic_only": control_b,
        "S1W_DIRECT_PD_GATE": "VALID" if control_a_ok else "INVALID",
        "rule": "only control A can invalidate the direct-PD diagnostic; B cannot adjudicate FALCON dynamic gait",
    }


@dataclass
class Context:
    model: object
    policy_indices: tuple[int, ...]
    auditor: object
    support_local: dict[str, np.ndarray]
    surface_vertices: dict[str, np.ndarray]
    physical: dict
    lower_limits: np.ndarray
    upper_limits: np.ndarray
    gait_forward_max_m: float


def context_from_frozen_geometry() -> Context:
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    import s1n_natural_stance_true_palm_qualification as s1n
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
    from push_falcon_s1s_morphology_atlas import CollisionAuditor

    components = s1n.load_components()
    _raw, physical, _provenance = physical_palmar_frame_payload()
    palms = cp2c.load_calibrated_palms(_raw)
    support, vertices = {}, {}
    for side in ("left", "right"):
        surface = np.asarray(cp2c.surface_vertices(palms[side]), dtype=np.float64)
        vertices[side] = surface
        frame, offset = np.asarray(physical[side]["rotation"]), np.asarray(physical[side]["offset"])
        local = (surface - offset[None, :]) @ frame
        support[side] = np.mean(surface[np.abs(local[:, 0] - np.max(local[:, 0])) <= 5.e-4], axis=0)
    envelope = json.loads((S1V_ROOT / "s1v_gait_swept_envelope.json").read_text())
    if envelope.get("status") != "PASS": raise RuntimeError("S1W_S1V_GAIT_ENVELOPE_NOT_PASS")
    gait_forward_max_m = float(envelope["gait_envelope"]["KNEE_SHIN_FORWARD_SWEEP"]["max_m"])
    policy = np.asarray(components["policy_q_indices"], dtype=np.int64)
    lower = np.asarray(components["model"].lowerPositionLimit[policy[15:]], dtype=np.float64)
    upper = np.asarray(components["model"].upperPositionLimit[policy[15:]], dtype=np.float64)
    return Context(components["model"], tuple(components["policy_q_indices"]), CollisionAuditor(components), support, vertices, physical, lower, upper, gait_forward_max_m)


def compose(context: Context, q_lower: np.ndarray, q_upper: np.ndarray) -> np.ndarray:
    q = np.zeros(context.model.nq, dtype=np.float64)
    q[list(context.policy_indices)] = np.concatenate((q_lower, q_upper))
    return q


def hand_state(context: Context, q_model: np.ndarray, root: np.ndarray, root_R: np.ndarray, box: np.ndarray) -> tuple[dict, object]:
    import pinocchio as pin
    data = context.model.createData(); pin.forwardKinematics(context.model, data, q_model); pin.updateFramePlacements(context.model, data)
    hands = {}
    for side in ("left", "right"):
        frame = data.oMf[context.model.getFrameId(f"{side}_rubber_hand")]
        R, p = root_R @ frame.rotation, root + root_R @ frame.translation
        support = p + R @ context.support_local[side]
        physical_R = R @ np.asarray(context.physical[side]["rotation"], dtype=np.float64)
        surface = context.surface_vertices[side] @ R.T + p
        hands[side] = {"support": support, "normal": physical_R[:, 0], "distal": physical_R[:, 2], "surface_B": surface - box[None, :]}
    return hands, data


def elbows(context: Context, data, root: np.ndarray, root_R: np.ndarray) -> dict[str, float]:
    def point(name: str) -> np.ndarray:
        return root + root_R @ data.oMf[context.model.getFrameId(name)].translation
    return {side: angle(point(f"{side}_shoulder_pitch_link") - point(f"{side}_elbow_link"), point(f"{side}_wrist_yaw_link") - point(f"{side}_elbow_link")) for side in ("left", "right")}


def dynamic_leg_clearance(context: Context, d: float, root_height: float) -> float:
    del root_height
    # S1V swept every frozen USD knee/shin/foot vertex across the full gait.
    # A rear plane at d is separated in +X from every vertex by this amount;
    # Euclidean clearance can only be larger.
    return float(d - context.gait_forward_max_m)


def clearance(collision: dict, tokens: tuple[str, ...]) -> float:
    values = [float(record["signed_distance_m"]) for name, record in collision["per_link_box_clearance"].items() if any(token in name for token in tokens)]
    return float(min(values)) if values else float("inf")


def solve_candidate(context: Context, snapshot: dict, eta: np.ndarray, *, start: np.ndarray | None = None, max_nfev: int = 280) -> dict:
    from scipy.optimize import least_squares

    d, z, separation = map(float, eta)
    root, root_R = np.asarray(snapshot["root"], dtype=np.float64), np.asarray(snapshot["root_R"], dtype=np.float64)
    lower, prior = np.asarray(snapshot["q_lower"], dtype=np.float64), np.asarray(snapshot["q_upper"], dtype=np.float64)
    rear = np.asarray((root[0] + d, root[1], 0.), dtype=np.float64)
    box = rear + np.asarray((.70, 0., .40), dtype=np.float64)
    targets = {"left": np.asarray((rear[0] - GAP_M, rear[1] + separation * .5, z)), "right": np.asarray((rear[0] - GAP_M, rear[1] - separation * .5, z))}

    def residual(q_upper: np.ndarray) -> np.ndarray:
        q_model = compose(context, lower, q_upper); hands, data = hand_state(context, q_model, root, root_R, box)
        values: list[float] = []
        for side in ("left", "right"):
            values.extend((hands[side]["support"] - targets[side]) / .010)
            values.extend((hands[side]["normal"] - np.asarray((1., 0., 0.))) / .075)
            values.extend((hands[side]["distal"] - np.asarray((0., 0., -1.))) / .13)
        elbow = elbows(context, data, root, root_R)
        values.extend((np.asarray((elbow["left"], elbow["right"])) - 115.) / 24.)
        values.extend((q_upper - prior) / 1.8)
        return np.asarray(values, dtype=np.float64)

    initial = prior if start is None else np.asarray(start, dtype=np.float64)
    solved = least_squares(residual, np.clip(initial, context.lower_limits + 1.e-6, context.upper_limits - 1.e-6), bounds=(context.lower_limits + 1.e-6, context.upper_limits - 1.e-6), max_nfev=max_nfev, ftol=2.e-8, xtol=2.e-8, gtol=2.e-8)
    q_upper = solved.x; q_model = compose(context, lower, q_upper)
    hands, data = hand_state(context, q_model, root, root_R, box); elbow = elbows(context, data, root, root_R)
    collision = context.auditor.audit(q_model, root, root_R, box)
    wrist = clearance(collision, ("wrist", "elbow", "forearm"))
    nonhand = min((float(record["signed_distance_m"]) for record in collision["per_link_box_clearance"].values() if record["group"] != "hand_full"), default=float("inf"))
    hand_metrics, reasons = {}, []
    for side in ("left", "right"):
        surface = hands[side]["surface_B"]
        normal_error, distal_error = angle(hands[side]["normal"], (1., 0., 0.)), angle(hands[side]["distal"], (0., 0., -1.))
        support = hands[side]["support"]
        inside = bool(surface[:, 1].min() >= -.33 and surface[:, 1].max() <= .33 and .60 <= support[2] <= .75)
        hand_metrics[side] = {"support_world_m": support, "palm_normal_error_deg": normal_error, "finger_down_error_deg": distal_error, "support_gap_m": float(rear[0] - support[0]), "surface_inside_rear_face": inside}
    dyn = dynamic_leg_clearance(context, d, float(root[2]))
    if collision["self_collision"]: reasons.append("SELF_COLLISION")
    if max(value["palm_normal_error_deg"] for value in hand_metrics.values()) > 15.: reasons.append("PALM_NORMAL_OVER_15DEG")
    if max(value["finger_down_error_deg"] for value in hand_metrics.values()) > 25.: reasons.append("FINGER_DOWN_OVER_25DEG")
    if any(not value["surface_inside_rear_face"] for value in hand_metrics.values()): reasons.append("PALM_OUTSIDE_REAR_FACE")
    if min(elbow.values()) < 90. or max(elbow.values()) > 145.: reasons.append("ELBOW_OUTSIDE_90_145")
    if wrist < .020: reasons.append("WRIST_FOREARM_CLEARANCE_LT_20MM")
    if nonhand < .005: reasons.append("NONHAND_BOX_CLEARANCE_LT_5MM")
    if dyn < .030: reasons.append("DYNAMIC_LEG_CLEARANCE_LT_30MM")
    objective = float(solved.cost + 1000. * len(reasons) + max(0., .030 - wrist) * 300. + max(0., .035 - dyn) * 200.)
    return {"eta": {"d_surface_m": d, "z_contact_m": z, "hand_separation_m": separation}, "q_upper_14d": q_upper, "q_lower_15d": lower, "q_ref_29": np.concatenate((lower, q_upper)), "root_position_world_m": root, "root_rotation_world": root_R, "box_rear_plane_world_x": float(rear[0]), "box_center_world_m": box, "hands": hand_metrics, "elbow_angle_deg": elbow, "wrist_forearm_clearance_m": wrist, "nonhand_clearance_m": nonhand, "dynamic_min_leg_clearance_m": dyn, "self_collision": bool(collision["self_collision"]), "collision": collision, "solver": {"success": bool(solved.success), "cost": float(solved.cost), "nfev": int(solved.nfev)}, "hard_reasons": reasons, "hard_pass": not reasons, "objective": objective}


def rank_key(candidate: dict):
    return (not candidate["hard_pass"], candidate["objective"], -candidate["wrist_forearm_clearance_m"], -candidate["dynamic_min_leg_clearance_m"])


def search(context: Context, snapshot: dict, *, samples: int, seed: int) -> list[dict]:
    from scipy.stats import qmc
    sampler = qmc.Sobol(d=3, scramble=True, seed=seed)
    unit = sampler.random_base2(int(math.ceil(math.log2(samples))))[:samples]
    bounds = np.asarray(((.285, .345), (.60, .75), (.28, .52)), dtype=np.float64)
    rows = []
    for eta in qmc.scale(unit, bounds[:, 0], bounds[:, 1]):
        rows.append(solve_candidate(context, snapshot, eta))
    # Local joint refinement from the eight strongest global candidates.  It
    # does not expand the three authorized task-space bounds and never edits lower.
    for candidate in sorted(rows, key=rank_key)[:N_REFINE]:
        refined = solve_candidate(context, snapshot, np.asarray(list(candidate["eta"].values())), start=np.asarray(candidate["q_upper_14d"]), max_nfev=720)
        refined["local_refinement_of"] = candidate["eta"]
        rows.append(refined)
    return sorted(rows, key=rank_key)


def draw_attach_sixway(root: Path, context: Context, candidates: list[tuple[str, dict]]) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pinocchio as pin
    fig, axes = plt.subplots(len(candidates), 2, figsize=(14, max(3.7, 3.6 * len(candidates))), constrained_layout=True)
    if len(candidates) == 1: axes = np.asarray([axes])
    edges = (("pelvis", "left_hip_pitch_link"), ("left_hip_pitch_link", "left_knee_link"), ("left_knee_link", "left_ankle_roll_link"), ("pelvis", "right_hip_pitch_link"), ("right_hip_pitch_link", "right_knee_link"), ("right_knee_link", "right_ankle_roll_link"), ("torso_link", "left_shoulder_pitch_link"), ("left_shoulder_pitch_link", "left_elbow_link"), ("left_elbow_link", "left_wrist_yaw_link"), ("torso_link", "right_shoulder_pitch_link"), ("right_shoulder_pitch_link", "right_elbow_link"), ("right_elbow_link", "right_wrist_yaw_link"))
    for row, (label, candidate) in enumerate(candidates):
        model_q = compose(context, np.asarray(candidate["q_lower_15d"]), np.asarray(candidate["q_upper_14d"])); data = context.model.createData(); pin.forwardKinematics(context.model, data, model_q); pin.updateFramePlacements(context.model, data)
        root_pos, R = np.asarray(candidate["root_position_world_m"]), np.asarray(candidate["root_rotation_world"])
        points = {name: root_pos + R @ data.oMf[context.model.getFrameId(name)].translation for edge in edges for name in edge}
        rear, box = float(candidate["box_rear_plane_world_x"]), np.asarray(candidate["box_center_world_m"])
        for axis, projection, name in ((axes[row, 0], (1, 2), "front"), (axes[row, 1], (0, 2), "side")):
            for first, second in edges:
                a, b = points[first], points[second]; axis.plot((a[projection[0]], b[projection[0]]), (a[projection[1]], b[projection[1]]), "-o", color="#263238", lw=1.5, ms=2.5)
            if name == "front": axis.add_patch(plt.Rectangle((box[1] - .35, 0.), .70, .80, fill=False, ec="#a04000", lw=2))
            else: axis.add_patch(plt.Rectangle((rear, 0.), 1.40, .80, fill=False, ec="#a04000", lw=2))
            for side, color in (("left", "#0077b6"), ("right", "#d1495b")):
                p = np.asarray(candidate["hands"][side]["support_world_m"]); axis.scatter([p[projection[0]]], [p[projection[1]]], c=color, s=24)
            axis.set_aspect("equal", adjustable="box"); axis.set_title(name); axis.grid(alpha=.25)
        h = candidate["hands"]; e = candidate["elbow_angle_deg"]; eta = candidate["eta"]
        axes[row, 0].set_title(f"{label} | d={eta['d_surface_m']:.3f} z={eta['z_contact_m']:.3f} sep={eta['hand_separation_m']:.3f} | palm={h['left']['palm_normal_error_deg']:.1f}/{h['right']['palm_normal_error_deg']:.1f} finger={h['left']['finger_down_error_deg']:.1f}/{h['right']['finger_down_error_deg']:.1f} elbow={e['left']:.0f}/{e['right']:.0f} wrist={candidate['wrist_forearm_clearance_m']*1000:.0f}mm leg={candidate['dynamic_min_leg_clearance_m']*1000:.0f}mm", fontsize=8, loc="left")
    path = root / "S1W_ATTACH_6WAY.png"; fig.savefig(path, dpi=180); plt.close(fig); return str(path)


def runtime_geometry(context: Context, state: dict) -> dict:
    q = np.asarray(state["joint_pos_official_29"], dtype=np.float64); root = np.asarray(state["root_pos_w"], dtype=np.float64); R = rotation_wxyz(np.asarray(state["root_quat_wxyz"], dtype=np.float64)); box = np.asarray(state["box_state_w"], dtype=np.float64)[:3]
    model_q = np.zeros(context.model.nq); model_q[list(context.policy_indices)] = q
    hands, data = hand_state(context, model_q, root, R, box); elbow = elbows(context, data, root, R); collision = context.auditor.audit(model_q, root, R, box)
    return {"palm_normal_error_left_deg": angle(hands["left"]["normal"], (1., 0., 0.)), "palm_normal_error_right_deg": angle(hands["right"]["normal"], (1., 0., 0.)), "finger_down_left_deg": angle(hands["left"]["distal"], (0., 0., -1.)), "finger_down_right_deg": angle(hands["right"]["distal"], (0., 0., -1.)), "elbow_left_deg": elbow["left"], "elbow_right_deg": elbow["right"], "wrist_forearm_clearance_m": clearance(collision, ("wrist", "elbow", "forearm")), "self_collision": bool(collision["self_collision"])}


def runtime_gate(executor, context: Context, candidate: dict) -> dict:
    """Real lower actor at zero command, fixed selected upper ref, precontact box."""
    from falcon_g1.verified_push_executor import PushReset
    import cv2
    executor.reset(PushReset(upper_q_14d=np.asarray(candidate["q_upper_14d"], dtype=np.float32), rear_face_x_m=4.0))
    # The reference is fixed throughout this real-lower settle.  This removes
    # a reference-switch transient from the 1-s precontact gate while still
    # using no lower joint target other than the official actor output.
    stable, _ = zero_stand(executor, duration_s=ATTACH_SETTLE_S, upper=np.asarray(candidate["q_upper_14d"], dtype=np.float32))
    root = np.asarray(stable["root_pos_w"], dtype=np.float64); rear = root[0] + float(candidate["eta"]["d_surface_m"])
    box = np.asarray((rear + .70, root[1], .40, 1., 0., 0., 0.), dtype=np.float32)
    executor.box.write_root_pose_to_sim(executor.torch.as_tensor(box[None], device=executor.sim.device)); executor.box.write_root_velocity_to_sim(executor.torch.zeros((1, 6), device=executor.sim.device)); executor.box.write_data_to_sim(); executor.sim.step(render=True); executor._update_all()
    start = executor.state(); start_feet = feet(start); rows = []; writers = {}
    try:
        for index in range(int(round(ATTACH_RUNTIME_S / DT))):
            state = executor.step((0., 0., 0.), np.asarray(candidate["q_upper_14d"], dtype=np.float32), base_height_command=.75, waist_dofs_command=(0., 0., 0.), stand_command=0.)
            geometry = runtime_geometry(context, state); row = {"time_s": float((index + 1) * DT), "foot_slip_m": body_foot_slip(state, start_feet), "root_height_m": float(state["root_height"]), "root_pitch_deg": math.degrees(float(state["pitch"])), "fall": bool(state["fall"]), "left_hand_force_N": float(state["left_box_contact_force"]), "right_hand_force_N": float(state["right_box_contact_force"]), "illegal_force_N": float(state["illegal_box_contact_force"]), "box_vx_B": float(state["box_vx_B"]), **geometry}; rows.append(row)
            if index % 2 == 0:
                for view, image in (("main", state["main_rgb"]), ("side", state["side_rgb"])):
                    if image is None: continue
                    frame = np.asarray(image)[..., :3].copy(); lines = (f"S1W attach {candidate['candidate_id']} | official lower vx=0", f"t={row['time_s']:.2f}s slip={row['foot_slip_m']*1000:.1f}mm root={row['root_height_m']:.3f}m", f"palm={row['palm_normal_error_left_deg']:.1f}/{row['palm_normal_error_right_deg']:.1f} elbow={row['elbow_left_deg']:.0f}/{row['elbow_right_deg']:.0f}", f"hand N={row['left_hand_force_N']:.2f}/{row['right_hand_force_N']:.2f} illegal={row['illegal_force_N']:.2f} fall={int(row['fall'])}")
                    for line_no, line in enumerate(lines): cv2.putText(frame, line, (10, 24 + 20 * line_no), cv2.FONT_HERSHEY_SIMPLEX, .45, (255, 255, 255), 2, cv2.LINE_AA); cv2.putText(frame, line, (10, 24 + 20 * line_no), cv2.FONT_HERSHEY_SIMPLEX, .45, (10, 10, 10), 1, cv2.LINE_AA)
                    if view not in writers:
                        path = executor.run_root / f"{candidate['candidate_id']}_attach_runtime_{view}.mp4"; writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 25., (frame.shape[1], frame.shape[0]));
                        if not writer.isOpened(): raise RuntimeError("S1W_ATTACH_VIDEO_OPEN_FAILED")
                        writers[view] = writer
                    writers[view].write(frame)
    finally:
        for writer in writers.values(): writer.release()
    illegal = any(row["illegal_force_N"] > ILLEGAL_CONTACT_N for row in rows); contact = any(row["left_hand_force_N"] > HAND_CONTACT_N or row["right_hand_force_N"] > HAND_CONTACT_N for row in rows); fall = any(row["fall"] for row in rows); slip = max(row["foot_slip_m"] for row in rows)
    status = "STRONG_PASS" if not (illegal or contact or fall) and slip <= .020 else "TRAINABLE_PASS" if not (illegal or contact or fall) and slip <= .050 else "FAIL"
    return {"candidate_id": candidate["candidate_id"], "status": status, "max_foot_slip_m": slip, "reasons": (["FALL"] if fall else []) + (["ILLEGAL"] if illegal else []) + (["UNEXPECTED_BOX_CONTACT"] if contact else []) + (["FOOT_SLIP_OVER_50MM"] if slip > .050 else []), "rows": rows, "videos": {view: str(executor.run_root / f"{candidate['candidate_id']}_attach_runtime_{view}.mp4") for view in writers}}


def snapshot_payload(state: dict) -> dict:
    return {"root": np.asarray(state["root_pos_w"], dtype=np.float64), "root_R": rotation_wxyz(np.asarray(state["root_quat_wxyz"], dtype=np.float64)), "q_lower": np.asarray(state["joint_pos_official_29"], dtype=np.float64)[:15], "q_upper": np.asarray(state["joint_pos_official_29"], dtype=np.float64)[15:], "feet_world_m": feet(state)}


def write_candidate_csv(path: Path, candidates: list[dict]) -> None:
    fields = ("candidate_id", "hard_pass", "objective", "d_surface_m", "z_contact_m", "hand_separation_m", "palm_max_deg", "finger_max_deg", "elbow_min_deg", "elbow_max_deg", "wrist_forearm_clearance_m", "dynamic_min_leg_clearance_m", "hard_reasons")
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for item in candidates:
            writer.writerow({"candidate_id": item["candidate_id"], "hard_pass": item["hard_pass"], "objective": item["objective"], "d_surface_m": item["eta"]["d_surface_m"], "z_contact_m": item["eta"]["z_contact_m"], "hand_separation_m": item["eta"]["hand_separation_m"], "palm_max_deg": max(value["palm_normal_error_deg"] for value in item["hands"].values()), "finger_max_deg": max(value["finger_down_error_deg"] for value in item["hands"].values()), "elbow_min_deg": min(item["elbow_angle_deg"].values()), "elbow_max_deg": max(item["elbow_angle_deg"].values()), "wrist_forearm_clearance_m": item["wrist_forearm_clearance_m"], "dynamic_min_leg_clearance_m": item["dynamic_min_leg_clearance_m"], "hard_reasons": ";".join(item["hard_reasons"])})


def main() -> int:
    args = parse_args(); root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    from falcon_g1.cp1_policy import DEFAULT_JOINT_POS
    from falcon_g1.verified_push_executor import PushReset, VerifiedPushExecutor
    # Pinocchio/FCL must be loaded before Isaac Sim registers its own C++ types.
    # This is the same S1V geometry, only moved before app creation.
    context = context_from_frozen_geometry()
    app = VerifiedPushExecutor.launch_app(enable_cameras=True); executor = VerifiedPushExecutor(root, render=True, camera_views=True)
    try:
        executor.construct(); default_upper = np.asarray(DEFAULT_JOINT_POS[15:], dtype=np.float32)
        calibration = calibrate_direct_gate(executor, default_upper); write_json(root / "s1w_gate_calibration.json", calibration)
        if calibration["S1W_DIRECT_PD_GATE"] != "VALID":
            write_json(root / "s1w_final_status.json", {"S1W_STATUS": "S1W_DIRECT_PD_GATE_INVALID", "training_started": False})
            print("S1W_DIRECT_PD_GATE=INVALID", flush=True); return 2
        executor.reset(PushReset(upper_q_14d=default_upper, rear_face_x_m=4.0)); attach_state, attach_rows = zero_stand(executor, duration_s=ATTACH_SETTLE_S, upper=default_upper)
        snapshot = snapshot_payload(attach_state); write_json(root / "s1w_attach_lower_s0.json", {"stage": "ATTACH_LOWER_S0", "duration_s": ATTACH_SETTLE_S, "command": {"vx": 0., "vy": 0., "wz": 0., "stand": 0.}, "root": snapshot["root"], "root_rotation": snapshot["root_R"], "q_lower_15d": snapshot["q_lower"], "q_upper_observed_14d": snapshot["q_upper"], "feet_world_m": snapshot["feet_world_m"], "tail_max_base_speed_mps": max(float(np.linalg.norm((row["base_vx_b"], row["base_vy_b"]))) for row in attach_rows[-25:])})
        candidates = search(context, snapshot, samples=N_GLOBAL, seed=20260815)
        hard = [item for item in candidates if item["hard_pass"]]
        # Label geometry outputs first.  Runtime will promote only actual passers.
        selected = (hard or candidates)[:6]
        for index, candidate in enumerate(selected, 1):
            candidate["candidate_id"] = f"A{index}"; np.savez_compressed(root / f"S1W_A{index}_attach_reference.npz", q_upper_14d=np.asarray(candidate["q_upper_14d"]), q_lower_15d=np.asarray(candidate["q_lower_15d"]), root=np.asarray(candidate["root_position_world_m"]), root_rotation=np.asarray(candidate["root_rotation_world"]), eta=np.asarray(list(candidate["eta"].values())))
        draw_attach_sixway(root, context, [(item["candidate_id"], item) for item in selected]); write_candidate_csv(root / "s1w_attach_candidates.csv", selected)
        runtime = {item["candidate_id"]: runtime_gate(executor, context, item) for item in selected[:3]}
        passes = [item for item in selected[:3] if runtime[item["candidate_id"]]["status"] != "FAIL"]
        # One authorized, upper-only local fallback around the best geometry if needed.
        fallback_used = False
        if len(passes) <= 1:
            fallback_used = True
            local = search(context, snapshot, samples=N_FALLBACK, seed=20260816)
            for candidate in local:
                if not candidate["hard_pass"]: continue
                candidate["candidate_id"] = f"F{len(runtime)+1}"; outcome = runtime_gate(executor, context, candidate); runtime[candidate["candidate_id"]] = outcome
                if outcome["status"] != "FAIL": passes.append(candidate)
                if len(passes) >= 2: break
        ordered_runtime = sorted((entry for entry in runtime.values() if entry["status"] != "FAIL"), key=lambda entry: (entry["status"] != "STRONG_PASS", entry["max_foot_slip_m"]))
        attach_top = [entry["candidate_id"] for entry in ordered_runtime[:3]]
        status = "ATTACH_RUNTIME_PASS" if len(ordered_runtime) >= 2 else "S1W_ATTACH_REFERENCE_BLOCKED"
        payload = {"stage": "S1W_ATTACH_REFERENCE_QUALIFICATION", "status": status, "ATTACH_LOWER_S0": "saved", "search": {"global_samples": N_GLOBAL, "local_refinement_count": N_REFINE, "fallback_used": fallback_used, "fallback_max_samples": N_FALLBACK}, "requirements": {"d_surface_range_m": [.285, .345], "precontact_gap_m": GAP_M, "canonical_frame": "S1T/S1V PHYSICAL_PALMAR_FACE", "lower_root_feet": "fixed to measured ATTACH_LOWER_S0 during upper-only geometry solve"}, "selected_geometry": selected, "runtime": runtime, "runtime_pass_count": len(ordered_runtime), "ATTACH_TOP": attach_top, "training_permitted": bool(len(ordered_runtime) >= 2), "image": str(root / "S1W_ATTACH_6WAY.png")}
        write_json(root / "s1w_attach_qualification.json", payload); write_json(root / "s1w_final_status.json", {"S1W_STATUS": status, "training_started": False, "attach_top": attach_top})
        print("S1W_ATTACH_STATUS=" + status, flush=True); return 0 if status == "ATTACH_RUNTIME_PASS" else 2
    except BaseException as exc:
        write_json(root / "s1w_attach_failure.json", {"exception_type": type(exc).__name__, "exception": repr(exc), "traceback": traceback.format_exc()}); raise
    finally:
        executor.close()
        for _ in range(3): app.update()
        app.close(wait_for_replicator=False, skip_cleanup=False)


if __name__ == "__main__":
    raise SystemExit(main())
