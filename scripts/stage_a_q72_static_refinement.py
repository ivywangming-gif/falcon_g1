#!/usr/bin/env python3
"""One bounded, static-only q72 refinement from CP2C_XB0p34.

This is deliberately not a posture search.  It performs one local,
seed-regularized solve against the calibrated physical-palm collision-mesh
anchor, then records the direct geometry gate required before any Stage-A
stock-policy canary or training is allowed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
ONNX = FALCON / "sim2real/models/falcon/g1_29dof.onnx"
ONNX_SHA256 = "8ac8f51875b878a79d9b5782e702b66572697e204ed262e2002b55631f3105d0"
XB034_STATIC = RUNS / "cp2c_high_contact_forward_reach_20260809_static/static_candidates.json"

TARGET_X_B_M = 0.34
TARGET_HALF_SEPARATION_M = 0.18
TARGET_Z_W_M = 0.72
BOX_TOP_Z_M = 0.80

# These are solver locality/regularization settings, not robot joint limits.
LOCAL_TRUST_REGION_RAD = 0.45
Q_SEED_REGULARIZATION_SCALE_RAD = 0.32
SYMMETRY_REGULARIZATION_SCALE_RAD = 0.25
POSITION_OBJECTIVE_SCALE_M = 0.008
AXIS_OBJECTIVE_SCALE = 0.12
MAX_NFEV = 180


def clean(value):
    if isinstance(value, dict):
        return {key: clean(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(item) for item in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (bool, str)) or value is None:
        return value
    return str(value)


def write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def import_context():
    sys.path[:0] = [str(REPO / "scripts"), str(REPO / "src"), str(FALCON)]
    import pinocchio as pin
    import cp2b_front_reach_flipped_palm_search as search
    import cp2b_physical_palm_frame_calibration as calibration
    import cp2c_high_contact_forward_reach as cp2c
    from sim2real.utils.arm_ik.robot_arm_ik import G1_29_ArmIK

    return pin, search, calibration, cp2c, G1_29_ArmIK


def load_xb034_seed() -> np.ndarray:
    payload = json.loads(XB034_STATIC.read_text())
    row = next(item for item in payload["candidates"] if item["candidate_id"] == "CP2C_XB0p34")
    seed = np.asarray(row["q_14d"], dtype=np.float64)
    if seed.shape != (14,) or not np.isfinite(seed).all():
        raise RuntimeError("XB0P34_SEED_INVALID")
    return seed


def make_physical_state(pin, model, data, q, patches, pose, cp2c):
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    result = {}
    for side, prefix in (("left", "L"), ("right", "R")):
        ee = data.oMf[model.getFrameId(f"{prefix}_ee")]
        patch_B = ee.translation + ee.rotation @ (
            np.asarray(patches[side]["local_patch_offset_m"], dtype=np.float64) - cp2c.EE_OFFSETS[side]
        )
        patch_W = pose["position_W"] + pose["rotation_W"] @ patch_B
        patch_R_W = pose["rotation_W"] @ ee.rotation @ np.asarray(patches[side]["patch_rotation_from_link"], dtype=np.float64)
        result[side] = {
            "palm_xyz_W": patch_W,
            "normal_W": patch_R_W[:, 0],
            "distal_W": patch_R_W[:, 2],
        }
    return result


def solve_one_local_refinement(pin, solver, seed, target, patches, pose, cp2c):
    from scipy.optimize import least_squares

    model = solver.reduced_robot.model
    data = model.createData()

    def residual(q):
        physical = make_physical_state(pin, model, data, q, patches, pose, cp2c)
        values = []
        for side in ("left", "right"):
            values.extend((physical[side]["palm_xyz_W"] - np.asarray(target[f"{side}_target_world"], dtype=np.float64)) / POSITION_OBJECTIVE_SCALE_M)
            values.extend((physical[side]["normal_W"] - cp2c.DESIRED_NORMAL) / AXIS_OBJECTIVE_SCALE)
            values.extend((physical[side]["distal_W"] - cp2c.DESIRED_DISTAL) / AXIS_OBJECTIVE_SCALE)
        values.extend((q - seed) / Q_SEED_REGULARIZATION_SCALE_RAD)
        values.extend((q[:7] - cp2c.MIRROR_SIGNS * q[7:]) / SYMMETRY_REGULARIZATION_SCALE_RAD)
        return np.asarray(values, dtype=np.float64)

    lower = np.maximum(np.asarray(model.lowerPositionLimit, dtype=np.float64), seed - LOCAL_TRUST_REGION_RAD)
    upper = np.minimum(np.asarray(model.upperPositionLimit, dtype=np.float64), seed + LOCAL_TRUST_REGION_RAD)
    result = least_squares(
        residual,
        seed,
        bounds=(lower, upper),
        max_nfev=MAX_NFEV,
        xtol=1e-10,
        ftol=1e-10,
        gtol=1e-10,
    )
    q = np.asarray(result.x, dtype=np.float64)
    metadata = {
        "method": "single_seed_bounded_physical_surface_least_squares",
        "candidate_count": 1,
        "seed_source": str(XB034_STATIC) + "#CP2C_XB0p34",
        "success": bool(result.success),
        "status": int(result.status),
        "message": str(result.message),
        "nfev": int(result.nfev),
        "cost": float(result.cost),
        "optimality": float(result.optimality),
        "local_trust_region_rad_per_joint": LOCAL_TRUST_REGION_RAD,
        "q_seed_regularization_scale_rad": Q_SEED_REGULARIZATION_SCALE_RAD,
        "symmetry_regularization_scale_rad": SYMMETRY_REGULARIZATION_SCALE_RAD,
        "position_objective_scale_m": POSITION_OBJECTIVE_SCALE_M,
        "axis_objective_scale": AXIS_OBJECTIVE_SCALE,
        "residual_l2": float(np.linalg.norm(residual(q))),
        "q_delta_14d": q - seed,
        "q_delta_l2_rad": float(np.linalg.norm(q - seed)),
        "q_delta_max_abs_rad": float(np.max(np.abs(q - seed))),
    }
    return q, metadata


def jacobian_diagnostic(q: np.ndarray, cp2c):
    import cp2c_xb034_dynamic_canary as canary

    return canary.jacobian_diagnostic({"q_14d": np.asarray(q, dtype=np.float64)})


def build_result(args):
    if not ONNX.exists() or sha256(ONNX) != ONNX_SHA256:
        raise RuntimeError("FROZEN_OFFICIAL_ONNX_SHA_MISMATCH")
    if not XB034_STATIC.exists():
        raise RuntimeError(f"XB0P34_STATIC_PROVENANCE_MISSING:{XB034_STATIC}")

    pin, search, calibration, cp2c, G1_29_ArmIK = import_context()
    seed = load_xb034_seed()
    _, meshes = calibration.load_meshes()
    palms = {side: calibration.identify_palm(meshes[f"{side}_rubber_hand"]) for side in ("left", "right")}
    patches = search.make_patches(palms)
    settled = json.loads(cp2c.POSE_JSON.read_text())
    T_WB = np.asarray(settled["settled_pelvis_T_WB"], dtype=np.float64)
    pose = {"position_W": T_WB[:3, 3], "rotation_W": T_WB[:3, :3]}
    solver = G1_29_ArmIK(
        Unit_Test=False,
        Visualization=False,
        robot_config={"ASSET_FILE": str(URDF), "ASSET_ROOT": str(URDF.parent)},
    )
    target = search.make_target(TARGET_X_B_M, TARGET_HALF_SEPARATION_M, TARGET_Z_W_M, pose, patches)
    q, local_solver = solve_one_local_refinement(pin, solver, seed, target, patches, pose, cp2c)
    static = cp2c.static_fk(search, solver, q, patches, pose, palms, target)
    max_position_error = float(max(static[side]["position_error_m"] for side in ("left", "right")))
    top_clearance = {side: float(BOX_TOP_Z_M - static[side]["palm_surface_top_z_W"]) for side in ("left", "right")}
    z_error = {side: float(static[side]["palm_xyz_W"][2] - TARGET_Z_W_M) for side in ("left", "right")}
    # Reuse the prior CP2B contact-position reporting threshold.  It is not a
    # new joint limit; the direct top-clearance condition is independently
    # required by the Stage-A specification.
    position_gate_m = float(search.POSITION_REPORT_GATE_M)
    gate = {
        "finite": bool(static["finite"]),
        "joint_limits_pass": bool(static["joint_limits_pass"]),
        "self_collision_pass": not bool(static["self_collision"]),
        "hands_in_front": bool(all(static[side]["hands_in_front"] for side in ("left", "right"))),
        "existing_position_report_gate_m": position_gate_m,
        "max_position_error_m": max_position_error,
        "position_within_existing_report_gate": bool(max_position_error <= position_gate_m),
        "future_box_top_clearance_m": top_clearance,
        "future_box_top_clearance_positive": bool(all(value > 0.0 for value in top_clearance.values())),
    }
    static_pass = bool(
        gate["finite"]
        and gate["joint_limits_pass"]
        and gate["self_collision_pass"]
        and gate["hands_in_front"]
        and gate["position_within_existing_report_gate"]
        and gate["future_box_top_clearance_positive"]
    )
    status = "STATIC_Q72_READY_FOR_STOCK_CANARY" if static_pass else "STOP_STATIC_Q72_GEOMETRY_FAIL"
    return {
        "stage": "STAGE_A_Q72_FALCON_POSTURE_LOCOMOTION_FINETUNE",
        "scientific_question": "Can one XB0p34-seeded local refinement meet the fixed q72 physical-palm geometry before locomotion training?",
        "target": {
            "x_B_m": TARGET_X_B_M,
            "half_separation_m": TARGET_HALF_SEPARATION_M,
            "physical_palm_contact_anchor_z_W_m": TARGET_Z_W_M,
            "future_box_dimensions_m": [1.40, 0.70, 0.80],
            "future_box_top_z_W_m": BOX_TOP_Z_M,
        },
        "control_contract": {
            "official_onnx": str(ONNX),
            "official_onnx_sha256": ONNX_SHA256,
            "urdf": str(URDF),
            "calibrated_physical_palm_mesh_source": str(RUNS / "cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json"),
            "physical_box_used": False,
            "contact_started": False,
            "locomotion_started": False,
            "training_started": False,
        },
        "seed_q_XB0p34_full_precision": seed,
        "q72_attempt_full_precision": q,
        "local_refinement": local_solver,
        "physical_palm_static_fk": static,
        "palm_z_error_to_0p72_m": z_error,
        "top_clearance_m": top_clearance,
        "jacobian": jacobian_diagnostic(q, cp2c),
        "static_geometry_gate": gate,
        "q72_accepted": static_pass,
        "STOCK_Q72_CANARY_STARTED": "NO",
        "TRAINING_STARTED": "NO",
        "STAGE_A_STATUS": status,
    }


def write_summary(path: Path, result) -> None:
    static = result["physical_palm_static_fk"]
    gate = result["static_geometry_gate"]
    lines = [
        "# Stage A q72 Static Refinement",
        "",
        f"- Status: `{result['STAGE_A_STATUS']}`",
        f"- Candidate count: `{result['local_refinement']['candidate_count']}` (one XB0p34-seeded local solve)",
        f"- q72 accepted: `{result['q72_accepted']}`",
        f"- Max calibrated physical-palm position error: `{gate['max_position_error_m']:.6f} m` (existing report gate `{gate['existing_position_report_gate_m']:.3f} m`)",
        f"- Future top clearance L/R: `{result['top_clearance_m']['left']:.6f}` / `{result['top_clearance_m']['right']:.6f} m`",
        f"- Physical palm z L/R: `{static['left']['palm_xyz_W'][2]:.6f}` / `{static['right']['palm_xyz_W'][2]:.6f} m`; target `{TARGET_Z_W_M:.2f} m`",
        f"- Limits/self-collision/front: `{static['joint_limits_pass']}` / `{not static['self_collision']}` / `{all(static[side]['hands_in_front'] for side in ('left', 'right'))}`",
        "",
        "No stock q72 locomotion canary, box/contact, or training was started.",
    ]
    path.write_text("\n".join(lines) + "\n")


def main() -> int:
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, default=RUNS / f"stage_a_q72_static_refinement_{stamp}")
    args = parser.parse_args()
    run_root = args.run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    result = build_result(args)
    result["RUN_ROOT"] = run_root
    write_json(run_root / "q72_attempt.json", {key: result[key] for key in ("target", "seed_q_XB0p34_full_precision", "q72_attempt_full_precision", "local_refinement", "physical_palm_static_fk", "palm_z_error_to_0p72_m", "top_clearance_m", "jacobian", "static_geometry_gate", "q72_accepted")})
    write_json(run_root / "result.json", result)
    write_summary(run_root / "summary.md", result)
    print(f"RUN_ROOT={run_root}")
    print(f"STAGE_A_STATUS={result['STAGE_A_STATUS']}")
    print("STOCK_Q72_CANARY_STARTED=NO")
    print("TRAINING_STARTED=NO")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
