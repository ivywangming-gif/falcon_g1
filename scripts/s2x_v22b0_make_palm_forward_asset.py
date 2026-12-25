#!/usr/bin/env python3
"""Build the non-destructive V22B0 palm-forward rubber-hand USD overlay.

The rotation is geometry-derived: the audited palm normal from the physical
calibration is mapped to robot-forward (+X) by the shortest rotation at the
approved OLD upper reference.  A compensating fixed-joint translation keeps
the calibrated palm centre at the same position, so this is an asset mount
change rather than an arm-joint posture search.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pinocchio as pin
from pxr import Gf, Sdf, Usd

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
SRC_USD = Path("/root/autodl-tmp/robotics/runs/falcon_proven_cp1_vx_pos_0p3_canary_20260805_110734/artifacts/g1_usd/g1_29dof_fakehand.usd")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
OLD_REF = Path("/root/autodl-tmp/robotics/runs/s2x_vofa_g1_baseline_contract_reset_v3_20260824/OLD_SPHERE_REFERENCE.json")
PALM_CAL = Path("/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343/physical_palm_frame.json")
OUT_DIR = REPO / ".cache/s2x_v22b0_palm_forward"
OUT_USD = OUT_DIR / "g1_29dof_rubberhand_palm_forward.usda"
OUT_JSON = OUT_DIR / "PALM_FORWARD_ASSET_CONTRACT.json"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def quat_to_R(q):
    # USD and Pinocchio here both use scalar-first quaternion ordering.
    w, x, y, z = np.asarray(q, dtype=float)
    return np.array([
        [1 - 2 * (y*y + z*z), 2 * (x*y - z*w), 2 * (x*z + y*w)],
        [2 * (x*y + z*w), 1 - 2 * (x*x + z*z), 2 * (y*z - x*w)],
        [2 * (x*z - y*w), 2 * (y*z + x*w), 1 - 2 * (x*x + y*y)],
    ])


def R_to_wxyz(R):
    t = float(np.trace(R))
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        w, x, y, z = .25*s, (R[2, 1]-R[1, 2])/s, (R[0, 2]-R[2, 0])/s, (R[1, 0]-R[0, 1])/s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        w, x, y, z = (R[2, 1]-R[1, 2])/s, .25*s, (R[0, 1]+R[1, 0])/s, (R[0, 2]+R[2, 0])/s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        w, x, y, z = (R[0, 2]-R[2, 0])/s, (R[0, 1]+R[1, 0])/s, .25*s, (R[1, 2]+R[2, 1])/s
    else:
        s = math.sqrt(1 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        w, x, y, z = (R[1, 0]-R[0, 1])/s, (R[0, 2]+R[2, 0])/s, (R[1, 2]+R[2, 1])/s, .25*s
    q = np.array([w, x, y, z])
    return q / np.linalg.norm(q)


def shortest_align(a, b):
    a = np.asarray(a, dtype=float); a /= np.linalg.norm(a)
    b = np.asarray(b, dtype=float); b /= np.linalg.norm(b)
    v = np.cross(a, b); c = float(a @ b); s = float(np.linalg.norm(v))
    if s < 1e-10:
        if c > 0:
            return np.eye(3)
        # Deterministic half-turn around a perpendicular axis.
        axis = np.array([0., 1., 0.]) if abs(a[0]) > .8 else np.array([1., 0., 0.])
        axis -= axis @ a * a; axis /= np.linalg.norm(axis)
        return 2 * np.outer(axis, axis) - np.eye(3)
    vx = np.array([[0., -v[2], v[1]], [v[2], 0., -v[0]], [-v[1], v[0], 0.]])
    return np.eye(3) + vx + vx @ vx * ((1 - c) / (s*s))


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    stage = Usd.Stage.Open(str(SRC_USD))
    if stage is None:
        raise RuntimeError(f"USD_OPEN_FAIL:{SRC_USD}")
    cal = json.loads(PALM_CAL.read_text())
    old = json.loads(OLD_REF.read_text())
    m = pin.buildModelFromUrdf(str(URDF)); q = np.zeros(29); q[:15] = np.asarray(__import__('falcon_g1.cp1_policy', fromlist=['DEFAULT_JOINT_POS']).DEFAULT_JOINT_POS)[:15]; q[15:] = np.asarray(old["upper_q_14d"], dtype=float)
    d = m.createData(); pin.forwardKinematics(m, d, q); pin.updateFramePlacements(m, d)
    root = stage.GetDefaultPrim().GetPath()
    records = {}
    overlay = Sdf.Layer.CreateNew(str(OUT_USD))
    overlay.subLayerPaths = [str(SRC_USD)]
    out_stage = Usd.Stage.Open(overlay.identifier)
    # A root override keeps composition explicit; all original authored mesh,
    # mass, inertia and material data remain in the source sublayer.
    out_stage.SetMetadata("metersPerUnit", 1.0)
    out_stage.SetMetadata("upAxis", "Z")
    out_stage.SetDefaultPrim(out_stage.GetPrimAtPath(root))
    for side in ("left", "right"):
        hand = f"{side}_rubber_hand"; wrist = f"{side}_wrist_yaw_link"; jpath = f"{root}/joints/{side}_hand_palm_joint"
        hf = d.oMf[m.getFrameId(hand)]; wf = d.oMf[m.getFrameId(wrist)]
        Rw = np.asarray(wf.rotation); n_local = np.asarray(cal[side]["n_palm_local"], dtype=float); p_local = np.asarray(cal[side]["p_palm_local"], dtype=float)
        n_world = Rw @ n_local; C = shortest_align(n_world, np.array([1., 0., 0.]))
        Rfix = Rw.T @ C @ Rw
        old_pos = np.array([.0415, .003 if side == "left" else -.003, 0.])
        new_pos = old_pos + p_local - Rfix @ p_local
        Rnew = Rw @ Rfix
        hand_prim = out_stage.OverridePrim(f"{root}/{hand}")
        orient = hand_prim.GetAttribute("xformOp:orient"); trans = hand_prim.GetAttribute("xformOp:translate")
        orient.Set(Gf.Quatd(*[float(x) for x in R_to_wxyz(Rnew)])); trans.Set(Gf.Vec3d(*[float(x) for x in (np.asarray(wf.translation) + Rw @ new_pos)]))
        jp = out_stage.OverridePrim(jpath)
        jp.GetAttribute("physics:localPos0").Set(Gf.Vec3f(*[float(x) for x in new_pos]))
        jp.GetAttribute("physics:localRot0").Set(Gf.Quatf(*[float(x) for x in R_to_wxyz(Rfix)]))
        records[side] = {
            "palm_normal_local": n_local.tolist(), "old_palm_normal_world": n_world.tolist(),
            "new_palm_normal_world": (C @ n_world).tolist(), "normal_error_to_box_plus_x_deg": float(np.degrees(np.arccos(np.clip((C @ n_world)[0], -1., 1.)))),
            "shortest_world_rotation_deg": float(np.degrees(np.arccos(np.clip((np.trace(C)-1)/2, -1., 1.)))),
            "fixed_joint_local_pos0_old_m": old_pos.tolist(), "fixed_joint_local_pos0_new_m": new_pos.tolist(),
            "fixed_joint_local_rot0_new_wxyz": R_to_wxyz(Rfix).tolist(), "palm_center_local_m": p_local.tolist(),
            "palm_center_preserved_by_compensation": True,
            "mass_kg": .170,
        }
    out_stage.GetRootLayer().Save()
    contract = {
        "asset": str(OUT_USD), "source_asset": str(SRC_USD), "source_sha256": sha256(SRC_USD),
        "variant": "V22B0_PALM_FORWARD_RUBBERHAND", "robot_dof": 29,
        "visual_collision": "same original rubber-hand mesh sublayers; no sphere/capsule/pad added",
        "geometry_source": str(PALM_CAL), "target_rear_palm_normal_world": [1., 0., 0.],
        "rotation_method": "shortest geometry-derived normal alignment at OLD upper reference; compensating translation preserves palm center",
        "hands": records, "mass_inertia": "preserved from source USD/URDF in hand body frame",
    }
    OUT_JSON.write_text(json.dumps(contract, indent=2) + "\n")
    print(f"VARIANT_USD={OUT_USD}")
    print(f"CONTRACT={OUT_JSON}")
    for side, rec in records.items(): print(side, "old_normal", rec["old_palm_normal_world"], "new_normal", rec["new_palm_normal_world"], "rot_deg", rec["shortest_world_rotation_deg"], "joint_pos0_new", rec["fixed_joint_local_pos0_new_m"], "q_wxyz", rec["fixed_joint_local_rot0_new_wxyz"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
