#!/usr/bin/env python3
"""S2H-Z2 qualification of the already-selected S2H-Z best template.

This script deliberately does not solve IK, sweep templates, train, or alter
the FALCON controller.  It reuses the saved static q and the verified single
environment executor for one no-box qualification followed (only on pass) by
one slow 5-mm pre-contact box run.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
STATIC_ROOT = RUNS / "s2h_z_whole_body_push_template_20260822_044827"
STATIC_BEST = STATIC_ROOT / "STATIC_BEST.json"
FROZEN_USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for p in (REPO / "src", REPO / "scripts", FALCON):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
from falcon_g1.verified_push_executor import PushReset

DT_CONTROL = 0.020
BOX_DIMS = np.asarray((1.40, 0.70, 0.80), dtype=np.float64)
BOX_HALF_X = 0.70
PALM_TO_FACE = 0.063  # frozen geometric offset used by S2H-Z static artifact


def clean(x):
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, np.generic):
        return clean(x.item())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        return int(x)
    return x if x is None or isinstance(x, (str, bool)) else str(x)


def dump(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def angle_deg(v, ref=(1.0, 0.0, 0.0)):
    a = np.asarray(v, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    a /= max(np.linalg.norm(a), 1.0e-12)
    b /= max(np.linalg.norm(b), 1.0e-12)
    return float(np.degrees(np.arccos(np.clip(np.dot(a, b), -1.0, 1.0))))


def reduced_q_to_upper14(q_reduced):
    """Map the saved reduced model (waist + 14 arms) to official upper order."""
    q = np.asarray(q_reduced, dtype=np.float64)
    if q.shape != (17,):
        raise RuntimeError(f"S2H_Z2_SAVED_Q_SHAPE:{q.shape}")
    return q[3:17].astype(np.float32)


def body_patch(executor, state, side):
    from falcon_g1.verified_push_executor import rotation_wxyz
    idx = executor._hand_indices[side]
    R = rotation_wxyz(np.asarray(state["body_quat_wxyz"][idx], dtype=np.float64))
    p = np.asarray(state["body_pos_w"][idx], dtype=np.float64)
    physical = executor.physical_frame[side]
    offset = np.asarray(physical["offset"], dtype=np.float64)
    patch_R_local = np.asarray(physical["rotation"], dtype=np.float64)
    patch_p = p + R @ offset
    patch_R = R @ patch_R_local
    return patch_p, patch_R


def virtual_clearance(executor, state, box_rear_x, box_y, box_z=0.40):
    """Conservative point/centre clearance for wrist/forearm/elbow links."""
    body_names = list(executor.robot.body_names)
    box_min = np.asarray((box_rear_x, box_y - .35, box_z - .40), dtype=np.float64)
    box_max = np.asarray((box_rear_x + 1.40, box_y + .35, box_z + .40), dtype=np.float64)
    candidates = []
    for i, name in enumerate(body_names):
        lower = str(name).lower()
        if not any(k in lower for k in ("wrist", "forearm", "elbow")):
            continue
        p = np.asarray(state["body_pos_w"][i], dtype=np.float64)
        d = np.maximum(np.maximum(box_min - p, 0.0), p - box_max)
        outside = float(np.linalg.norm(d))
        inside = bool(np.all(p >= box_min) and np.all(p <= box_max))
        if inside:
            inside_margin = float(np.min(np.minimum(p - box_min, box_max - p)))
            outside = -inside_margin
        candidates.append((outside, str(name)))
    if not candidates:
        return None, ""
    value, name = min(candidates, key=lambda x: x[0])
    return float(value), name


def no_box_rollout(executor, upper, duration_s=3.0):
    print("S2H_Z2_BEFORE_NOBOX_RESET", flush=True)
    state0 = executor.reset(PushReset(upper_q_14d=upper, rear_face_x_m=4.0))
    print("S2H_Z2_AFTER_NOBOX_RESET", flush=True)
    initial_root = np.asarray(state0["root_pos_w"], dtype=np.float64)
    # The virtual box is translated with the desired command.  This avoids
    # penalising a walking robot merely because a static visual proxy stays
    # behind; the fixed two-point geometry is the realized initial PALMAR_FACE
    # pair and only its x-coordinate advances at the command speed.
    p0 = {s: body_patch(executor, state0, s)[0] for s in ("left", "right")}
    normal_errors = []
    position_errors = []
    clearances = []
    rows = []
    steps = int(round(duration_s / DT_CONTROL))
    for _ in range(steps):
        print("S2H_Z2_BEFORE_NOBOX_STEP", t if "t" in locals() else 0.0, flush=True)
        state = executor.step((.3, 0.0, 0.0), upper, base_height_command=.75,
                              waist_dofs_command=(0.0, 0.0, 0.0), stand_command=1.0)
        t = float(state["time_s"])
        print("S2H_Z2_AFTER_NOBOX_STEP", t, flush=True)
        for side in ("left", "right"):
            p, R = body_patch(executor, state, side)
            target = p0[side] + np.asarray((.3 * t, 0.0, 0.0))
            position_errors.append(float(np.linalg.norm(p - target)))
            normal_errors.append(angle_deg(R[:, 0]))
        box_rear = float(initial_root[0] + .38 + .3 * t)
        clearance, offender = virtual_clearance(executor, state, box_rear, float(initial_root[1]))
        if clearance is not None:
            clearances.append(clearance)
        rows.append({
            "time_s": t, "root_vx_mps": float(state["base_vx_b"]),
            "root_vy_mps": float(state["base_vy_b"]), "root_wz_radps": float(state["base_wz_b"]),
            "root_z_m": float(state["root_height"]), "roll_rad": float(state["roll"]),
            "pitch_rad": float(state["pitch"]), "yaw_rad": float(state["yaw"]),
            "left_position_error_m": float(np.linalg.norm(body_patch(executor, state, "left")[0] - (p0["left"] + np.asarray((.3*t,0,0))))),
            "right_position_error_m": float(np.linalg.norm(body_patch(executor, state, "right")[0] - (p0["right"] + np.asarray((.3*t,0,0))))),
            "left_normal_error_deg": angle_deg(body_patch(executor, state, "left")[1][:,0]),
            "right_normal_error_deg": angle_deg(body_patch(executor, state, "right")[1][:,0]),
            "virtual_clearance_m": clearance, "virtual_clearance_offender": offender,
            "fall": bool(state["fall"]), "illegal_contact": bool(state["illegal_contact"]),
        })
        if state["fall"]:
            break
    last2 = [r for r in rows if r["time_s"] >= max(0.0, rows[-1]["time_s"] - 2.0)]
    result = {
        "duration_s": float(rows[-1]["time_s"] if rows else 0.0),
        "rows": rows,
        "root_vx_last2s_mps": float(np.mean([r["root_vx_mps"] for r in last2])) if last2 else None,
        "root_vx_mean_mps": float(np.mean([r["root_vx_mps"] for r in rows])) if rows else None,
        "fall": bool(any(r["fall"] for r in rows)),
        "illegal_contact": bool(any(r["illegal_contact"] for r in rows)),
        "palmar_position_error_max_m": float(max(position_errors, default=float("nan"))),
        "palmar_position_error_mean_m": float(np.mean(position_errors)) if position_errors else None,
        "palmar_normal_error_max_deg": float(max(normal_errors, default=float("nan"))),
        "palmar_normal_error_mean_deg": float(np.mean(normal_errors)) if normal_errors else None,
        "minimum_virtual_wrist_forearm_clearance_m": float(min(clearances, default=float("nan"))),
        "virtual_clearance_offender": min(rows, key=lambda r: r["virtual_clearance_m"] if r["virtual_clearance_m"] is not None else 1e9)["virtual_clearance_offender"] if rows else "",
        "command": [0.3, 0.0, 0.0], "walking_flag": 1.0,
    }
    result["pass"] = bool(
        not result["fall"] and not result["illegal_contact"]
        and result["root_vx_last2s_mps"] is not None and result["root_vx_last2s_mps"] >= .22
        and result["palmar_normal_error_max_deg"] <= 15.0
        and result["palmar_position_error_max_m"] <= .05
        and result["minimum_virtual_wrist_forearm_clearance_m"] >= .03
    )
    return result


def box_rear_for_gap(executor, state, gap):
    positions = []
    for side in ("left", "right"):
        idx = executor._hand_indices[side]
        from falcon_g1.verified_push_executor import rotation_wxyz
        R = rotation_wxyz(np.asarray(state["body_quat_wxyz"][idx], dtype=np.float64))
        p = np.asarray(state["body_pos_w"][idx], dtype=np.float64)
        verts = np.asarray(executor._palm_vertices[side], dtype=np.float64) @ R.T + p
        positions.append(float(np.max(verts[:, 0])))
    return float(max(positions) + gap)


def move_box_rear(executor, rear_x, y=0.0, z=.40):
    pose = executor.torch.tensor([[rear_x + BOX_HALF_X, y, z, 1., 0., 0., 0.]], device=executor.sim.device, dtype=executor.torch.float32)
    executor.box.write_root_pose_to_sim(pose)
    executor.box.write_root_velocity_to_sim(executor.torch.zeros((1, 6), device=executor.sim.device, dtype=executor.torch.float32))
    executor.box.write_data_to_sim()


def real_box_rollout(executor, upper, duration_s=4.0):
    far = executor.reset(PushReset(upper_q_14d=upper, rear_face_x_m=4.0))
    rear0 = box_rear_for_gap(executor, far, .005)
    state0 = executor.reset(PushReset(upper_q_14d=upper, rear_face_x_m=rear0))
    rear = float(state0["box_state_w"][0] - BOX_HALF_X)
    rows = []
    first = {"left": None, "right": None}
    first_body = None
    bilateral_start = None
    steps = int(round(duration_s / DT_CONTROL))
    for _ in range(steps):
        t_before = float(executor._control_steps * DT_CONTROL)
        # Move the box the final 5 mm at 0.01 m/s only until first contact;
        # thereafter the box is fully dynamic and untouched by the harness.
        if first_body is None and t_before <= .50:
            rear_t = rear - .01 * t_before
            move_box_rear(executor, rear_t)
        state = executor.step((0.0, 0.0, 0.0), upper, base_height_command=.75,
                              waist_dofs_command=(0.0, 0.0, 0.0), stand_command=0.0)
        left = bool(state["left_allowed_contact"])
        right = bool(state["right_allowed_contact"])
        if first["left"] is None and left:
            first["left"] = float(state["time_s"])
            first_body = "left PALMAR_FACE"
        if first["right"] is None and right:
            first["right"] = float(state["time_s"])
            if first_body is None:
                first_body = "right PALMAR_FACE"
        bilateral = left and right
        if bilateral and bilateral_start is None:
            bilateral_start = float(state["time_s"])
        rows.append({
            "time_s": float(state["time_s"]), "left_contact": left, "right_contact": right,
            "bilateral": bilateral, "left_force_N": float(state["left_box_contact_force"]),
            "right_force_N": float(state["right_box_contact_force"]), "box_vx_mps": float(state["box_vx_B"]),
            "box_x_m": float(state["box_x"]), "root_vx_mps": float(state["base_vx_b"]),
            "illegal_contact": bool(state["illegal_contact"]), "illegal_link": str(state["illegal_box_link"]),
            "fall": bool(state["fall"]), "rear_command_x_m": float(rear - .01 * min(t_before, .5)) if first_body is None else None,
        })
        if bilateral_start is not None and float(state["time_s"]) - bilateral_start >= .5:
            break
        if state["fall"] or state["illegal_contact"]:
            break
    bilateral_times = [r["time_s"] for r in rows if r["bilateral"]]
    duration = 0.0
    if bilateral_times:
        duration = float(len(bilateral_times) * DT_CONTROL)
    return {
        "duration_s": float(rows[-1]["time_s"] if rows else 0.0), "rows": rows,
        "initial_rear_face_x_m": rear, "initial_signed_gap_m": .005,
        "first_contact_body": first_body, "first_left_contact_time_s": first["left"],
        "first_right_contact_time_s": first["right"], "first_to_second_delay_s": (abs(first["left"] - first["right"]) if first["left"] is not None and first["right"] is not None else None),
        "bilateral_duration_s": duration, "bilateral_fraction": float(np.mean([r["bilateral"] for r in rows])) if rows else 0.0,
        "peak_left_force_N": float(max((r["left_force_N"] for r in rows), default=0.0)),
        "peak_right_force_N": float(max((r["right_force_N"] for r in rows), default=0.0)),
        "illegal_wrist_forearm_contact": bool(any(r["illegal_contact"] for r in rows)),
        "fall": bool(any(r["fall"] for r in rows)), "box_displacement_m": float(rows[-1]["box_x_m"] - rows[0]["box_x_m"]) if rows else 0.0,
        "pass": bool(duration >= .5 and not any(r["fall"] for r in rows) and not any(r["illegal_contact"] for r in rows)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", type=Path, required=True)
    args = ap.parse_args()
    root = args.run_root.resolve(); root.mkdir(parents=True, exist_ok=True)
    static = json.loads(STATIC_BEST.read_text())
    # Recover q from the saved sweep record; this is artifact lookup, not a new IK solve.
    if "q_reduced" not in static:
        sweep = json.loads((STATIC_ROOT / "static_template_sweep.json").read_text())
        matches = [c for c in sweep.get("candidates", []) if c.get("candidate_id") == static.get("candidate_id")]
        if len(matches) != 1:
            raise RuntimeError("S2H_Z2_SAVED_BEST_Q_NOT_FOUND")
        static = matches[0]
    upper = reduced_q_to_upper14(static["q_reduced"])
    symmetry = abs(float(static["half_separation_m"]) - .17) < 1e-9
    gate = {
        "palm_normal_error_deg": float(static["palm_normal_error_deg"]),
        "palm_normal_gate_deg": 15.0,
        "normal_pass": float(static["palm_normal_error_deg"]) <= 15.0,
        "minimum_nonpalm_clearance_m": float(static["minimum_wrist_forearm_elbow_clearance_m"]),
        "clearance_gate_m": .03,
        "clearance_pass": float(static["minimum_wrist_forearm_elbow_clearance_m"]) >= .03,
        "joint_margin_min_rad": float(static["joint_margin_min_rad"]),
        "joint_margin_pass": float(static["joint_margin_min_rad"]) > 0.0,
        "symmetric_points_pass": bool(symmetry),
        "hidden_rejection_reasons": [],
    }
    static_pass = all(gate[k] for k in ("normal_pass", "clearance_pass", "joint_margin_pass", "symmetric_points_pass"))
    gate["STATIC_PASS"] = bool(static_pass)
    dump(root / "static_gate_reinterpretation.json", {"candidate": static["candidate_id"], "gate": gate, "fingers_constraint": "removed", "orientation_constraint": "PALMAR_FACE normal only", "waist_pitch_range_rad": [0.0, 0.0], "base_height_modified": False, "q_upper_14d": upper})
    if not static_pass:
        dump(root / "S2H_Z2_RESULT.json", {"STATIC_PASS": False, "gate": gate})
        print(json.dumps({"STATIC_PASS": False, "gate": gate}, indent=2))
        return 0

    from falcon_g1.verified_push_executor import PushReset, VerifiedPushExecutor
    app = VerifiedPushExecutor.launch_app(enable_cameras=False)
    executor = VerifiedPushExecutor(root, render=False, camera_views=False)
    try:
        executor.construct()
        print("S2H_Z2_AFTER_CONSTRUCT", flush=True)
        no_box = no_box_rollout(executor, upper)
        dump(root / "no_box_dynamic_metrics.json", no_box)
        real_box = None
        if no_box["pass"]:
            real_box = real_box_rollout(executor, upper)
            dump(root / "real_box_seed42_metrics.json", real_box)
        result = {"STATIC_PASS": True, "static_gate": gate, "no_box": no_box, "real_box": real_box, "official_waist_pitch_range_rad": [0.0, 0.0], "training_started": False}
        dump(root / "S2H_Z2_RESULT.json", result)
        print(json.dumps({"STATIC_PASS": True, "no_box_pass": no_box["pass"], "no_box_root_vx_last2s_mps": no_box["root_vx_last2s_mps"], "real_box": None if real_box is None else {"first_contact_body": real_box["first_contact_body"], "bilateral_duration_s": real_box["bilateral_duration_s"], "pass": real_box["pass"]}}, indent=2))
    finally:
        executor.close()
        app.close()


if __name__ == "__main__":
    main()
