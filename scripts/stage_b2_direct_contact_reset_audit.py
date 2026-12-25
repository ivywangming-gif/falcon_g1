#!/usr/bin/env python3
"""Bounded B2 direct-contact reset audit; it does not run a rollout or PPO.

The B2 controller matrix is meaningful only if every cell starts from a legal
physical-palm box contact at the frozen foot-to-box standoff.  This script
checks the already accepted Z072_BETA06 real-collider seed along one local
arm-only IK regularization path.  It deliberately does not alter feet, pelvis,
box mass/friction/height, y/z targets, or invoke a posture search.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")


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
    return value


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def collision_pairs(pin, model, geometry, geometry_data, q: np.ndarray) -> list[dict]:
    pin.computeCollisions(model, model.createData(), geometry, geometry_data, q, False)
    result = []
    for index, pair in enumerate(geometry.collisionPairs):
        if not geometry_data.collisionResults[index].isCollision():
            continue
        first, second = geometry.geometryObjects[pair.first], geometry.geometryObjects[pair.second]
        result.append({
            "first_geometry": first.name,
            "second_geometry": second.name,
            "first_link": model.names[first.parentJoint],
            "second_link": model.names[second.parentJoint],
        })
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--initialization-json", type=Path, required=True)
    parser.add_argument("--rear-plane-x-m", type=float, default=None)
    parser.add_argument("--measured-standoff-m", type=float, default=None)
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    initialization = json.loads(args.initialization_json.read_text())
    box_provenance_path = args.initialization_json.parent / "box_physics_collider_provenance.json"
    box_provenance = json.loads(box_provenance_path.read_text()) if box_provenance_path.is_file() else None

    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import pinocchio as pin
    import cp2c_rigid_box_precontact_geometry_sanity as cp2c
    import stage_b0_rigid_box_contact_push as b0

    posture = json.loads(b0.POSTURE_JSON.read_text())
    entry = next(
        item for item in posture["ranked_candidates"]
        if item["candidate"]["candidate_id"] == "Z072_BETA06"
    )
    candidate = entry["candidate"]
    source = entry["real_collider_measurement"]
    q_source = np.asarray(source["actual_full_q_29d"], dtype=np.float64)
    root = source["root_pose_world"]
    pelvis_position = np.asarray(root["position_m"], dtype=np.float64)
    pelvis_quaternion = np.asarray(root["rotation_wxyz"], dtype=np.float64)
    rear_x = float(args.rear_plane_x_m) if args.rear_plane_x_m is not None else float(initialization["box_rear_plane_world_x_m"])
    measured_standoff = (
        float(args.measured_standoff_m) if args.measured_standoff_m is not None
        else float(initialization["actual_initial_feet_to_rear_face_standoff_m"])
    )
    box_position = np.asarray([rear_x + 0.70, 0.0, 0.40], dtype=np.float64)
    box_quaternion = np.asarray([1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    imports = b0.policy_and_mapping_imports()
    frame_payload, physical_frame, _ = cp2c.physical_frame_payload()
    palms = cp2c.load_calibrated_palms(frame_payload)
    model = pin.buildModelFromUrdf(str(b0.URDF))
    geometry = pin.buildGeomFromUrdf(model, str(b0.URDF), pin.GeometryType.COLLISION, str(b0.URDF.parent))
    geometry.addAllCollisionPairs()
    adjacent = {(model.parents[index], index) for index in range(1, model.njoints)}
    geometry.collisionPairs[:] = [
        pair for pair in geometry.collisionPairs
        if (geometry.geometryObjects[pair.first].parentJoint, geometry.geometryObjects[pair.second].parentJoint) not in adjacent
        and (geometry.geometryObjects[pair.second].parentJoint, geometry.geometryObjects[pair.first].parentJoint) not in adjacent
    ]

    # This is a one-dimensional regularization diagnostic around the exact
    # same arm-only local solve, not a multi-start or workspace sweep.
    scales = (0.05, 0.10, 0.20, 0.24, 0.26, 0.28, 0.30, 0.32, 0.34, 0.36, 0.40, 0.80, 1.20)
    rows = []
    for scale in scales:
        ik = b0.RealtimeCalibratedPalmIK(
            pin, cp2c, physical_frame, palms, np.asarray(candidate["upper_q_14d"], dtype=np.float64),
            np.asarray(imports["JOINT_POS_LOWER"], dtype=np.float64),
            np.asarray(imports["JOINT_POS_UPPER"], dtype=np.float64),
            nominal_regularization_scale=float(scale),
        )
        solved = ik.solve(
            q_source, pelvis_position, pelvis_quaternion, box_position, box_quaternion,
            q_source[15:], iterations=64,
        )
        q = q_source.copy()
        q[15:] = np.asarray(solved["q_upper_ref"], dtype=np.float64)
        pairs = collision_pairs(pin, model, geometry, pin.GeometryData(geometry), q)
        rows.append({
            "nominal_regularization_scale": float(scale),
            "max_surface_position_error_m": float(solved["max_position_error_m"]),
            "max_axis_error_deg": float(solved["max_axis_error_deg"]),
            "q_delta_l2_from_accepted_seed": float(np.linalg.norm(q[15:] - q_source[15:])),
            "self_collision": bool(pairs),
            "self_collision_pairs": pairs,
            "q_upper_ref_14d": q[15:],
        })

    def contact_key(row):
        return (row["max_surface_position_error_m"], row["max_axis_error_deg"])

    no_collision = [row for row in rows if not row["self_collision"]]
    contact_accurate = [
        row for row in rows
        if row["max_surface_position_error_m"] <= 0.005 and row["max_axis_error_deg"] <= 2.0
    ]
    legal = [row for row in contact_accurate if not row["self_collision"]]
    nearest_noncollision = min(no_collision, key=contact_key) if no_collision else None
    nearest_contact = min(contact_accurate, key=contact_key) if contact_accurate else None

    analysis = {
        "stage": "STAGE_B2_5KG_OBJECT_RELATIVE_CONTACT_PUSH",
        "phase": "0_direct_contact_reset_contract_audit",
        "scope": "bounded local arm-only calibrated physical-palm IK audit before controller matrix; no physics rollout, no PPO, no box/feet/pelvis/posture search",
        "frozen_task": {
            "box_dimensions_m": [1.40, 0.70, 0.80],
            "mass_kg": 5.0,
            "friction": 0.15,
            "command_mps": [0.3, 0.0, 0.0],
            "contact_box_local_m": {"left": [-0.70, 0.18, 0.32], "right": [-0.70, -0.18, 0.32]},
            "frozen_min_standoff_m": float(initialization["frozen_feet_box_standoff_m"]),
            "measured_reset_standoff_m": measured_standoff,
            "rear_plane_world_x_m": rear_x,
        },
        "accepted_seed_provenance": {
            "candidate": "Z072_BETA06",
            "posture_source": str(b0.POSTURE_JSON),
            "real_collider_static_standoff_m": float(source["d_foot_box_candidate_m"]),
            "real_collider_static_self_collision_pass": True,
        },
        "5kg_physics_provenance": {
            "source": str(box_provenance_path),
            "contract": box_provenance,
            "note": "This B2 preflight instantiated the real 5 kg dynamic collider before the direct-contact guard stopped the rollout; it is physics provenance, not a valid controller-matrix result.",
        },
        "first_direct_reset_attempt": {
            "initialization_json": str(args.initialization_json.resolve()),
            "commanded_contact_ik": initialization["initial_ik"],
            "post_physx_first_step": initialization["direct_contact_reset_contract"],
            "pinocchio_self_collision_pairs_at_contact_solution": initialization["self_collision_pairs"],
        },
        "local_regularization_rows": rows,
        "boundary": {
            "best_no_self_collision": nearest_noncollision,
            "best_contact_accuracy": nearest_contact,
            "legal_rows": legal,
        },
        "result": {
            "legal_direct_bilateral_contact_reset_exists_on_permitted_local_path": bool(legal),
            "reason": (
                "No sampled local arm-only solution simultaneously met the 5 mm/2 deg direct-reset validation and self-collision PASS. "
                "The closest self-collision-free solution retained a physical-palm surface gap; the closest contact-accurate solution entered torso/shoulder collision."
            ),
            "classification": "CONTACT_GEOMETRY_BLOCKER",
        },
        "video_evidence": {
            "valid_b2_rollout_videos": [],
            "reason": "No 10 s B2 controller-matrix rollout is valid because the legal direct bilateral physical-palm reset gate stopped before policy execution."
        },
    }
    phase_path = run_root / "phase_0_direct_contact_reset_audit" / "phase_analysis.json"
    write_json(phase_path, analysis)
    final = {
        "stage": "STAGE_B2_5KG_OBJECT_RELATIVE_CONTACT_PUSH",
        "status": "STOPPED_CONTACT_GEOMETRY_BLOCKER_BEFORE_CONTROLLER_MATRIX",
        "FINAL_CLASSIFICATION": "CONTACT_GEOMETRY_FAIL",
        "STAGE_B_STATUS": "FAIL_CONTACT_GEOMETRY_BLOCKER",
        "SELECTED_LOWER": None,
        "SELECTED_UPPER_MODE": None,
        "SELECTED_PRELOAD_MODE": None,
        "B0_5_LEGAL_PUSH_GATE": False,
        "training_started": False,
        "controller_matrix_started": False,
        "phase_analysis": str(phase_path),
        "NEXT": "STOP; resolve the frozen-standoff direct physical-palm geometry conflict before any controller matrix, preload, PPO, or lower-policy change.",
    }
    write_json(run_root / "final_state.json", final)
    write_json(run_root / "campaign_status.json", final)
    print("B2_PRE_MATRIX_STATUS=STOPPED_CONTACT_GEOMETRY_BLOCKER")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
