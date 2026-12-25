#!/usr/bin/env python3
"""S1G bounded upper-only standoff repair candidate generator.

This is an offline, deterministic geometry audit.  It keeps the recovered Q1
lower/root/leg state fixed and solves only the fourteen upper coordinates for
the calibrated rubber-hand surface targets after a small +x box displacement.
No simulator rollout, policy update, or physics parameter is changed here.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
Q1_JSON = RUNS / "cp2b_front_palm_orientation_forensic_20260807_062243/rank1_q_14d.json"
HISTORICAL_REAR_X_M = 0.22569968651836086
ROOT_POS = np.asarray([0.0, 0.0, 0.8], dtype=np.float64)
ROOT_QUAT = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
BOX_DIMS = np.asarray([1.40, 0.70, 0.80], dtype=np.float64)
DELTA_X = (0.03, 0.06, 0.09, 0.12)
EXTENSION_DELTA_X = 0.15


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (float, np.floating)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer, bool)) or value is None or isinstance(value, str):
        return value
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--include-extension", action="store_true")
    parser.add_argument("--method", choices=("solver", "shoulder_pitch"), default="solver")
    args = parser.parse_args()
    output = args.output_root.resolve()
    output.mkdir(parents=True, exist_ok=True)
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), "/root/autodl-tmp/robotics/falcon_sandbox/FALCON"]

    import pinocchio as pin
    import stage_a0_static_audit as a0
    import cp2b_front_reach_flipped_palm_search as search
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    import stage_b0_rigid_box_contact_push as b0
    import b2r_contact_manifold_and_scene_push as b2r

    q1 = np.asarray(json.loads(Q1_JSON.read_text())["q_14d"], dtype=np.float64)
    if q1.shape != (14,) or not np.isfinite(q1).all():
        raise RuntimeError("S1G_Q1_INVALID")
    imports = b0.policy_and_mapping_imports()
    q_lower = np.asarray(imports["JOINT_POS_LOWER"], dtype=np.float64)
    q_upper = np.asarray(imports["JOINT_POS_UPPER"], dtype=np.float64)
    q_seed = np.asarray(imports["DEFAULT_JOINT_POS"], dtype=np.float64).copy()
    q_seed[15:] = q1
    if q_seed.shape != (29,):
        raise RuntimeError("S1G_FULL_Q_SEED_INVALID")

    frame_payload, physical_frame, frame_provenance = cp2c.physical_frame_payload()
    palms = cp2c.load_calibrated_palms(frame_payload)
    patches = search.make_patches(palms)
    model = pin.buildModelFromUrdf(str(b0.URDF))
    data = model.createData()
    geometry, geometry_data = b2r.build_collision_model(pin, model)
    shapes = b0.collision_groups(cp2c, b2r.ROBOT_BODY_NAMES)
    ik = b0.RealtimeCalibratedPalmIK(pin, cp2c, physical_frame, palms, q1, q_lower, q_upper, 1.5)
    box_quat = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    deltas = list(DELTA_X) + ([EXTENSION_DELTA_X] if args.include_extension else [])
    rows = []
    # Q1's calibrated physical support patch is deliberately the anchor.  It
    # is the proven D4 upper posture, so an S1G candidate moves that patch and
    # the box rear face together by the same +x amount.  This keeps y/z and
    # palm orientation unchanged and prevents an IK solver from inventing a
    # new high/low hand posture while trying to satisfy a wrist-origin target.
    d4_box_pos = np.asarray([HISTORICAL_REAR_X_M + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0], dtype=np.float64)
    d4_targets = ik.targets(d4_box_pos, box_quat)
    d4_state, _ = ik.state(q_seed, ROOT_POS, ROOT_QUAT, d4_targets)
    for delta in deltas:
        rear_x = HISTORICAL_REAR_X_M + delta
        box_pos = np.asarray([rear_x + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0], dtype=np.float64)
        # The calibrated support point, not wrist origin, defines the target.
        # Move the proven Q1 support pose with the box.  The extra box_pos
        # expression documents the exact physical rear-face relation used by
        # the dynamic runner; it is not a second geometry search.
        del box_pos
        targets = {}
        for side in ("left", "right"):
            target = dict(d4_targets[side])
            target["anchor_target_world_m"] = np.asarray(d4_state[side]["anchor_world_m"], dtype=np.float64) + np.asarray([delta, 0.0, 0.0], dtype=np.float64)
            target["contact_point_world_m"] = np.asarray(d4_state[side]["support_world_m"], dtype=np.float64) + np.asarray([delta, 0.0, 0.0], dtype=np.float64)
            target["s1g_target_semantics"] = "Q1 calibrated physical rubber-hand support patch translated with box +x"
            targets[side] = target
        if args.method == "shoulder_pitch":
            # Differential local reach: shoulder-pitch is the only changed
            # upper coordinate, mirrored on both arms.  The coefficient is
            # intentionally bounded and is not a whole-body IK/search.
            shoulder_delta = -4.0 * float(delta)
            q = q_seed.copy()
            q[15] += shoulder_delta
            q[22] += shoulder_delta
            solve_meta = {
                "method": "direct_mirrored_shoulder_pitch_only",
                "modified_upper_indices": [0, 7],
                "shoulder_pitch_delta_rad": shoulder_delta,
                "target": "calibrated Q1 support patch translated with box +x",
            }
        else:
            q, solve_meta = b2r.solve_upper_local(ik, q_seed, ROOT_POS, ROOT_QUAT, targets, q_lower, q_upper)
        metrics = b2r.pose_metrics(
            pin, b0, cp2c, a0, model, data, geometry, geometry_data, ik, palms,
            patches, shapes, q, ROOT_POS, ROOT_QUAT, np.eye(3), targets, rear_x,
            q_lower, q_upper, np.asarray(imports["JOINT_EFFORT_LIMIT"], dtype=np.float64),
        )
        by_group = {}
        for item in metrics["box_clearance"].values():
            group = b0.group_name(item["link"])
            if group not in by_group or item["signed_distance_m"] < by_group[group]["signed_distance_m"]:
                by_group[group] = item
        forbidden = {k: v for k, v in by_group.items() if k != "physical_palm_hand"}
        min_forbidden = min((float(v["signed_distance_m"]) for v in forbidden.values()), default=float("inf"))
        hand_state = {side: metrics["palm_state"][side] for side in ("left", "right")}
        hand_target_errors = {side: {
            "position_error_m": float(hand_state[side]["position_error_norm_m"]),
            "normal_error_deg": float(hand_state[side]["normal_error_deg"]),
            "distal_error_deg": float(hand_state[side]["distal_error_deg"]),
        } for side in ("left", "right")}
        hand_surface = metrics["patch"]
        surface_near = bool(
            all(float(hand_surface[s]["surface_front_gap_to_rear_plane_m"]) >= 0.0 for s in ("left", "right"))
            and max(float(hand_surface[s]["surface_front_gap_to_rear_plane_m"]) for s in ("left", "right")) <= 0.025
        )
        static_pass = bool(
            metrics["self_collision_pass"] and metrics["joint_limits_pass"]
            and metrics["nonpalm_box_clearance_pass"]
            and min_forbidden >= 0.0
            and (surface_near if args.method == "shoulder_pitch" else max(hand_target_errors[s]["position_error_m"] for s in hand_target_errors) <= 0.005)
            and max(hand_target_errors[s]["normal_error_deg"] for s in hand_target_errors) <= 12.0
            and max(hand_target_errors[s]["distal_error_deg"] for s in hand_target_errors) <= 20.0
            and all(bool(hand_surface[s]["inside_rear_face_yz"]) for s in ("left", "right"))
        )
        candidate_id = f"S1G_dx_{delta:.2f}m".replace(".", "p")
        candidate = {
            "candidate_id": candidate_id,
            "delta_x_extra_m": float(delta),
            "source": f"verified Q1 + bounded calibrated physical-rubber-hand upper-only {args.method} repair",
            "q_seed_source": str(Q1_JSON),
            "q_14d": q[15:],
            "full_q_29d": q,
            "root_fixed": True,
            "root_position_m": ROOT_POS,
            "root_rotation_wxyz": ROOT_QUAT,
            "box_rear_face_x_m": float(rear_x),
            "box_contact_local_m": {"left": [-0.70, 0.18, 0.32], "right": [-0.70, -0.18, 0.32]},
            "upper_local_solve": solve_meta,
            "static_metrics": {
                "pass": static_pass,
                "self_collision_pass": bool(metrics["self_collision_pass"]),
                "joint_limits_pass": bool(metrics["joint_limits_pass"]),
                "min_joint_limit_margin_rad": float(metrics["joint_limit_margin_min_rad"]),
                "nonpalm_box_clearance_pass": bool(metrics["nonpalm_box_clearance_pass"]),
                "min_forbidden_clearance_m": float(min_forbidden),
                "forbidden_clearance_by_group": forbidden,
                "hand_target_errors": hand_target_errors,
                "hand_surface": hand_surface,
                "surface_near_pass": surface_near,
                "q_delta_l2_from_q1": float(np.linalg.norm(q[15:] - q1)),
                "q_delta_max_abs_from_q1_rad": float(np.max(np.abs(q[15:] - q1))),
                "palm_state": hand_state,
            },
            "dynamic_gate_required": "4 s official lower + fixed candidate upper + zero upper residual + real dynamic 5 kg box",
        }
        write_json(output / f"{candidate_id}.json", candidate)
        rows.append(candidate)

    write_json(output / "s1g_static_candidates.json", {
        "stage": "S1G_LEGAL_HAND_ONLY_D_BASELINE",
        "status": "STATIC_AUDIT_COMPLETE",
        "historical_d4_rear_face_x_m": HISTORICAL_REAR_X_M,
        "deltas_tested_m": deltas,
        "fixed_contract": {"lower": "official recovered FALCON; frozen", "root_and_legs": "fixed", "command": [0.3, 0.0, 0.0], "box_dimensions_m": BOX_DIMS, "box_mass_kg": 5.0, "box_friction": 0.15, "contact_height_m": 0.72, "nominal_hand_y_m": [-0.18, 0.18], "physical_palm_frame": frame_provenance},
        "q1": q1,
        "candidates": rows,
        "static_pass_count": int(sum(bool(row["static_metrics"]["pass"]) for row in rows)),
    })
    print(json.dumps({"output_root": str(output), "rows": [{"candidate_id": r["candidate_id"], "static_pass": r["static_metrics"]["pass"], "min_forbidden_clearance_m": r["static_metrics"]["min_forbidden_clearance_m"], "q_delta_l2": r["static_metrics"]["q_delta_l2_from_q1"]} for r in rows]}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
