#!/usr/bin/env python3
"""Build the S2B ergonomic full-SE(3) push target family.

This is a bounded, deterministic target-family construction.  It uses the
frozen C1 task-space seed and canonical PALMAR_FACE frame, then solves only
the 14 arm joints for three fixed waist-pitch contexts.  It never copies a
29-D OmniContact pose and it does not run a posture search campaign.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np


C1_PATH = Path("/root/autodl-tmp/robotics/runs/s1zh_quick_c1_push_20260817_002/s1zh_static_c1.json")
FRAME_PATH = Path("/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json")
URDF = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf")
UPPER = tuple(range(15, 29))
WAIST_PITCH = 14


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def unit(x):
    x = np.asarray(x, dtype=float)
    return x / max(float(np.linalg.norm(x)), 1e-12)


def clean(x):
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, (np.floating, float)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer, int)):
        return int(x)
    return x


def rotvec(R):
    # Stable SO(3) logarithm for the small residuals used here.
    c = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    angle = float(np.arccos(c))
    if angle < 1e-8:
        return np.zeros(3)
    s = 2.0 * np.sin(angle)
    return angle / s * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def canonical_frame():
    # Frozen S1T/S1ZG convention: +x is PALMAR_FACE outward normal, +z is
    # distal/finger direction; straight push uses +x and fingers-down -z.
    normal = np.array([1.0, 0.0, 0.0])
    distal = np.array([0.0, 0.0, -1.0])
    lateral = unit(np.cross(distal, normal))
    R = np.column_stack((normal, lateral, distal))
    if np.linalg.det(R) < 0.99:
        raise RuntimeError("CANONICAL_PALMAR_FRAME_NOT_RIGHT_HANDED")
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    import pinocchio as pin
    from scipy.optimize import least_squares

    c1 = json.loads(C1_PATH.read_text())["C1"]
    q_c1 = np.asarray(c1["q_ref_29"], dtype=float)
    if q_c1.shape != (29,):
        raise RuntimeError("C1_Q_DIM_INVALID")
    model = pin.buildModelFromUrdf(str(URDF))
    data = model.createData()
    hand_ids = {s: model.getFrameId(f"{s}_rubber_hand") for s in ("left", "right")}
    frame_payload = json.loads(FRAME_PATH.read_text())
    offsets, patch_rot = {}, {}
    for side in ("left", "right"):
        offsets[side] = np.asarray(frame_payload[side]["p_palm_local"], dtype=float)
        R = np.asarray(frame_payload[side]["frame_from_link"], dtype=float).copy()
        R[:, 0] *= -1.0
        R[:, 1] *= -1.0
        patch_rot[side] = R

    def palms(q):
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        out = {}
        for side in ("left", "right"):
            h = data.oMf[hand_ids[side]]
            out[side] = {
                "position": h.translation + h.rotation @ offsets[side],
                "normal": unit(h.rotation @ patch_rot[side][:, 0]),
                "distal": unit(h.rotation @ patch_rot[side][:, 2]),
                "rotation": h.rotation @ patch_rot[side],
            }
        return out

    c1_fk = palms(q_c1)
    # Use the C1 pad geometry, symmetrised only within the already accepted
    # separation/height interval.  This removes the asymmetric arm demand
    # without changing the canonical orientation or adding a new pad.
    p_left, p_right = c1_fk["left"]["position"], c1_fk["right"]["position"]
    x = 0.5 * (p_left[0] + p_right[0])
    z = 0.5 * (p_left[2] + p_right[2])
    half_sep = 0.5 * float(c1["hand_separation_m"])
    target_R = canonical_frame()
    target = {
        "left": np.array([x, half_sep, z], dtype=float),
        "right": np.array([x, -half_sep, z], dtype=float),
    }
    # Three bounded torso contexts, not a search grid.  Negative pitch was
    # verified by FK to move the hands forward/up and reduce arm reach.
    contexts = (("ERG_A", -0.08), ("ERG_B", -0.12), ("ERG_C", -0.16))
    q_default = np.zeros(29, dtype=float)
    q_default[:15] = q_c1[:15]
    rows = []
    lower = np.asarray(model.lowerPositionLimit)[15:29]
    upper = np.asarray(model.upperPositionLimit)[15:29]
    for cid, pitch in contexts:
        q_seed = q_c1.copy()
        q_seed[WAIST_PITCH] = pitch

        def eval_q(arm):
            q = q_seed.copy(); q[15:] = arm
            pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
            rr = []
            for side in ("left", "right"):
                h = data.oMf[hand_ids[side]]
                p = h.translation + h.rotation @ offsets[side]
                R = h.rotation @ patch_rot[side]
                rr.extend((p - target[side]) / 0.05)
                rr.extend(rotvec(R @ target_R.T) / math.radians(12.0))
            # Gentle normalized joint-limit and C1 proximity regularization.
            arm = np.asarray(arm)
            rr.extend(0.04 * (arm - q_c1[15:]) / np.maximum(upper - lower, 0.2))
            return np.asarray(rr)

        sol = least_squares(eval_q, q_seed[15:], bounds=(lower, upper), max_nfev=180, ftol=1e-10, xtol=1e-10, gtol=1e-10)
        q = q_seed.copy(); q[15:] = sol.x
        actual = palms(q)
        pos_err = {s: float(np.linalg.norm(actual[s]["position"] - target[s])) for s in ("left", "right")}
        nerr = {s: float(np.degrees(np.arccos(np.clip(np.dot(actual[s]["normal"], target_R[:, 0]), -1.0, 1.0)))) for s in ("left", "right")}
        derr = {s: float(np.degrees(np.arccos(np.clip(np.dot(actual[s]["distal"], target_R[:, 2]), -1.0, 1.0)))) for s in ("left", "right")}
        margin = float(np.min(np.minimum(q[15:] - lower, upper - q[15:])))
        rows.append({
            "candidate_id": cid,
            "waist_pitch_rad": float(pitch),
            "q_29": q,
            "q_upper_14": q[15:],
            "task_target": {"left": target["left"], "right": target["right"], "rotation": target_R},
            "actual_palm": {s: {k: v for k, v in actual[s].items() if k != "rotation"} for s in ("left", "right")},
            "position_error_m": pos_err,
            "normal_error_deg": nerr,
            "finger_down_error_deg": derr,
            "mean_position_error_m": float(np.mean(list(pos_err.values()))),
            "mean_normal_error_deg": float(np.mean(list(nerr.values()))),
            "mean_finger_down_error_deg": float(np.mean(list(derr.values()))),
            "arm_joint_limit_margin_rad": margin,
            "max_abs_arm_delta_vs_C1_rad": float(np.max(np.abs(q[15:] - q_c1[15:]))),
            "solver": {"success": bool(sol.success), "cost": float(sol.cost), "nfev": int(sol.nfev), "method": "bounded Pinocchio FK finite-difference least-squares"},
        })
    out = {
        "schema": "S2B_ERGONOMIC_PUSH_TARGET_FAMILY_V1",
        "status": "PASS" if all(r["mean_position_error_m"] <= 0.06 and r["mean_normal_error_deg"] <= 15.0 and r["mean_finger_down_error_deg"] <= 20.0 for r in rows) else "FAIL",
        "c1_source": str(C1_PATH), "c1_sha256": sha256(C1_PATH), "frame_source": str(FRAME_PATH), "frame_sha256": sha256(FRAME_PATH), "urdf": str(URDF), "urdf_sha256": sha256(URDF),
        "canonical_frame": {"normal_axis_world": [1.0, 0.0, 0.0], "finger_distal_axis_world": [0.0, 0.0, -1.0], "lateral_axis_world": canonical_frame()[:, 1], "verified_from": "S1T/S1ZG PALMAR_FACE frame; x/y negated once"},
        "c1_reference": {"q_29": q_c1, "upper14": q_c1[15:], "waist_pitch_rad": float(q_c1[14]), "hand_separation_m": float(c1["hand_separation_m"]), "pad_height_mean_m": float(np.mean([c1["support"][s]["height_m"] for s in ("left", "right")])), "extreme_c1_wrist_yaw_abs_rad": float(max(abs(q_c1[21]), abs(q_c1[28])))},
        "construction": "C1 task-space geometry seed; symmetric separation/height average; three fixed waist contexts; arm-only bounded full-SE3 FK solve; no OmniContact q copied",
        "candidates": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(clean(out), indent=2, sort_keys=True) + "\n")
    print(json.dumps({"output": str(args.output), "status": out["status"], "candidates": [r["candidate_id"] for r in rows]}, indent=2))


if __name__ == "__main__":
    main()
