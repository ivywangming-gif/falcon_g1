#!/usr/bin/env python3
"""S2H-Z frozen two-point whole-body push-template sweep.

This is deliberately a non-learning, offline geometry stage.  The two box
contact points are fixed and mirror-symmetric.  The only palm orientation
hard constraint is the PALMAR_FACE normal; the spin about that normal is a
small sampled optimization variable used to maximize clearance and joint
margin.  Waist pitch is reported through the official command range rather
than invented as an extra IK degree of freedom.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
OFFICIAL_COMMIT = "a967a6d8494f57777cf8d266a644ac8e45833301"
ROOT_Z = 0.7984153032302856
BOX = np.array([1.40, 0.70, 0.80], dtype=float)
PALM_OFFSET = {"left": np.array([0.15, -0.075, 0.0]), "right": np.array([0.15, 0.075, 0.0])}
SIDES = ("left", "right")
ARM_NAMES = (
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
LEG_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
    "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
    "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
)
WAIST_NAMES = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
LOCK_NAMES = list(LEG_NAMES)
STAND_SEED = Path("/root/autodl-tmp/robotics/runs/s1zh_quick_c1_push_20260817_002/s1zh_static_c1.json")
ERG = Path("/root/autodl-tmp/robotics/runs/s2b_autonomous_push_workspace_to_straight_push_20260821/phase0/ERGONOMIC_PUSH_TARGETS.json")
STATS = Path("/root/autodl-tmp/robotics/runs/push_falcon_s1za_20260816_030000/s1za_posture_statistics.json")
PAD_TO_BOX_REAR_M = 0.063


def clean(x):
    if isinstance(x, dict): return {k: clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, (np.floating, float)): return float(x) if np.isfinite(x) else None
    if isinstance(x, (np.integer,)): return int(x)
    return x


def dump(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def unit(v):
    v = np.asarray(v, dtype=float)
    return v / max(float(np.linalg.norm(v)), 1e-12)


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(np.dot(unit(a), unit(b)), -1.0, 1.0))))


def make_spin_frame(spin):
    # PALMAR_FACE +x normal.  The in-plane axes are intentionally free.
    n = np.array([1., 0., 0.])
    y0 = np.array([0., 1., 0.]); z0 = np.array([0., 0., -1.])
    c, s = math.cos(spin), math.sin(spin)
    y = c * y0 + s * z0
    z = -s * y0 + c * z0
    return np.column_stack((n, y, z))


def patch_frames():
    import sys
    sys.path.insert(0, str(REPO / "src")); sys.path.insert(0, str(FALCON))
    from falcon_g1.physical_palmar_frame import physical_palmar_frame_payload
    _raw, physical, _prov = physical_palmar_frame_payload()
    return physical


def historical_heights():
    stats = json.loads(STATS.read_text())["variables"]
    # OmniContact wrist heights are measured from the box bottom.  Symmetrize
    # the left/right comfort quantiles before adding the 0.40 m box half-height.
    q25 = .5 * (stats["left_wrist_height_m"]["p25"] + stats["right_wrist_height_m"]["p25"])
    q50 = .5 * (stats["left_wrist_height_m"]["median"] + stats["right_wrist_height_m"]["median"])
    q75 = .5 * (stats["left_wrist_height_m"]["p75"] + stats["right_wrist_height_m"]["p75"])
    return [float(.4 + x) for x in (q25, q50, q75)]


def model_setup():
    import sys
    sys.path.insert(0, str(FALCON))
    import pinocchio as pin
    robot = pin.RobotWrapper.BuildFromURDF(str(URDF), str(URDF.parent))
    reduced = robot.buildReducedRobot(LOCK_NAMES, reference_configuration=np.zeros(robot.model.nq))
    geom = pin.buildGeomFromUrdf(reduced.model, str(URDF), pin.GeometryType.COLLISION, str(URDF.parent))
    geom.addAllCollisionPairs()
    adjacent = {(reduced.model.parents[i], i) for i in range(1, reduced.model.njoints)}
    geom.collisionPairs[:] = [pair for pair in geom.collisionPairs
                              if (geom.geometryObjects[pair.first].parentJoint, geom.geometryObjects[pair.second].parentJoint) not in adjacent
                              and (geom.geometryObjects[pair.second].parentJoint, geom.geometryObjects[pair.first].parentJoint) not in adjacent]
    data = reduced.model.createData(); gdata = pin.GeometryData(geom)
    return pin, reduced, geom, data, gdata


def q_seed(reduced):
    q = np.zeros(reduced.model.nq, dtype=float)
    if STAND_SEED.exists():
        c1 = json.loads(STAND_SEED.read_text()).get("q_upper_14d", [])
        if len(c1) == 14:
            for name, value in zip(ARM_NAMES, c1):
                q[reduced.model.joints[reduced.model.getJointId(name)].idx_q] = float(value)
    # C1 is a warm start only; waist remains official zero command.
    return q


def q_index(model, name):
    return int(model.joints[model.getJointId(name)].idx_q)


def target_pose(side, face_x, y, z, spin, patches, root_z):
    # Target is expressed directly in the calibrated physical hand-link frame.
    # Only the normal is hard; spin supplies a soft in-plane tie-breaker.
    R = make_spin_frame(spin)
    return np.array([face_x, y, z], dtype=float) - np.array([0., 0., root_z]), R

def solve_candidate(pin, reduced, data, patches, q0, face_x, z, spin, root_z):
    from scipy.optimize import least_squares
    frames = {s: int(reduced.model.getFrameId(f"{s}_rubber_hand")) for s in SIDES}
    targets = {s: target_pose(s, face_x, .17 if s == "left" else -.17, z, spin, patches, root_z) for s in SIDES}
    lb, ub = np.asarray(reduced.model.lowerPositionLimit), np.asarray(reduced.model.upperPositionLimit)
    for wn in WAIST_NAMES:
        wi = q_index(reduced.model, wn); lb[wi] = -1e-8; ub[wi] = 1e-8
    q0 = np.clip(np.asarray(q0, dtype=float), lb + 1e-9, ub - 1e-9)

    def fk(q):
        pin.forwardKinematics(reduced.model, data, q); pin.updateFramePlacements(reduced.model, data)
        return {s: data.oMf[frames[s]] for s in SIDES}

    def residual(q):
        poses = fk(q); out = []
        for s in SIDES:
            target, R = targets[s]; h = poses[s]
            patch = patches[s]
            p = h.translation + h.rotation @ np.asarray(patch["offset"], dtype=float)
            r = h.rotation @ np.asarray(patch["rotation"], dtype=float)
            # Position and palm-normal alignment are dominant.  In-plane spin
            # is only a soft tie-breaker, never a hard gate.
            out.extend((p - target) * 20.0)
            out.extend(np.cross(r[:, 0], R[:, 0]) * 2.0)
            # Cross-product alone cannot distinguish +normal from -normal.
            out.append(float(1.0 - np.dot(r[:, 0], R[:, 0])) * 4.0)
            out.extend((r[:, 1:] - R[:, 1:]).reshape(-1) * .04)
        out.extend((q - q0) * .01)
        return np.asarray(out)

    result = least_squares(residual, q0, bounds=(lb, ub), max_nfev=350, ftol=1e-10, xtol=1e-10, gtol=1e-10)
    q = np.asarray(result.x, dtype=float); poses = fk(q)
    fkinfo = {}
    for s in SIDES:
        target, R = targets[s]; h = poses[s]
        patch = patches[s]
        patch_p = h.translation + h.rotation @ np.asarray(patch["offset"], dtype=float)
        patch_R = h.rotation @ np.asarray(patch["rotation"], dtype=float)
        fkinfo[s] = {"patch_position_m": patch_p, "position_error_m": float(np.linalg.norm(patch_p - target)),
                     "palm_normal_error_deg": angle(patch_R[:, 0], np.array([1.,0.,0.])),
                     "patch_normal": patch_R[:, 0], "patch_rotation": patch_R,
                     "hand_position_local": h.translation, "hand_rotation_local": h.rotation}
    return q, result, fkinfo


def collision_clearance(pin, reduced, geom, gdata, data, q, face_x):
    """Return self-collision and sampled non-palm AABB clearance.

    The box occupies x=[face_x, face_x+1.4], y=[-.35,.35], z=[0,.8].
    The collision meshes are sampled at their vertices; hand meshes are
    excluded from the non-palm metric because the palm is the intended task
    contact.  Negative clearance means a non-palm vertex is inside the box.
    """
    pin.updateGeometryPlacements(reduced.model, data, geom, gdata, q)
    self_collision = bool(pin.computeCollisions(reduced.model, data, geom, gdata, q, False))
    best = float("inf"); offender = None
    arm_best = float("inf"); arm_offender = None
    for gi, obj in enumerate(geom.geometryObjects):
        name = str(obj.name).lower()
        if any(x in name for x in ("rubber_hand", "finger")): continue
        try: pts = np.asarray(obj.geometry.vertices(), dtype=float)
        except Exception: continue
        if pts.size == 0: continue
        pts = pts @ np.asarray(gdata.oMg[gi].rotation).T + np.asarray(gdata.oMg[gi].translation)
        dx = np.maximum(np.maximum(face_x - pts[:, 0], 0.), pts[:, 0] - (face_x + BOX[0]))
        dy = np.maximum(np.maximum(-.35 - pts[:, 1], 0.), pts[:, 1] - .35)
        dz = np.maximum(np.maximum(0. - pts[:, 2], 0.), pts[:, 2] - BOX[2])
        outside = np.sqrt(dx*dx + dy*dy + dz*dz)
        inside = (pts[:, 0] >= face_x) & (pts[:, 0] <= face_x + BOX[0]) & (pts[:, 1] >= -.35) & (pts[:, 1] <= .35) & (pts[:, 2] >= 0.) & (pts[:, 2] <= BOX[2])
        signed = outside.copy()
        signed[inside] = -np.minimum.reduce((pts[inside,0]-face_x, face_x+BOX[0]-pts[inside,0], pts[inside,1]+.35, .35-pts[inside,1], pts[inside,2], BOX[2]-pts[inside,2]))
        i = int(np.argmin(signed))
        if float(signed[i]) < best: best = float(signed[i]); offender = str(obj.name)
        if any(x in name for x in ("wrist", "forearm", "elbow")) and float(signed[i]) < arm_best:
            arm_best = float(signed[i]); arm_offender = str(obj.name)
    return {"self_collision": self_collision, "minimum_nonpalm_clearance_m": best, "nonpalm_offender": offender,
            "minimum_wrist_forearm_elbow_clearance_m": arm_best, "wrist_forearm_elbow_offender": arm_offender}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run-root", type=Path, default=None); args = ap.parse_args()
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    root = (args.run_root or (REPO.parent / "runs" / f"s2h_z_whole_body_push_template_{stamp}")).resolve(); root.mkdir(parents=True, exist_ok=True)
    pin, reduced, geom, data, gdata = model_setup(); patches = patch_frames(); qbase = q_seed(reduced)
    heights = historical_heights(); standoffs = [0.38, 0.47, 0.54]; spins = np.linspace(-math.pi, math.pi, 8, endpoint=False)
    waist_cfg = FALCON / "humanoidverse/config/env/decoupled_locomotion_stand_height_waist_wbc_ma_diff_force.yaml"
    waist_range = [-0.0, 0.0]
    if waist_cfg.exists():
        text = waist_cfg.read_text()
        import re
        m = re.search(r"fix_waist_pitch_range:\s*\[([^,]+),\s*([^\]]+)\]", text)
        if m: waist_range = [float(m.group(1)), float(m.group(2))]
    rows=[]
    for d in standoffs:
        # OmniContact reports pelvis-to-rear-face standoff.  The palm target is
        # the fixed rear-face point; a 30 mm precontact target is swept toward it.
        box_face_x = d
        pad_x = d - PAD_TO_BOX_REAR_M
        for z in heights:
            best=None; all_spin=[]
            for spin in spins:
                q, opt, fk = solve_candidate(pin, reduced, data, patches, qbase, pad_x, z, float(spin), 0.0)
                coll = collision_clearance(pin, reduced, geom, gdata, data, q, box_face_x)
                active_idx = [i for i in range(reduced.model.nq) if all(i != q_index(reduced.model, wn) for wn in WAIST_NAMES)]
                margin = float(np.min(np.minimum(q[active_idx] - reduced.model.lowerPositionLimit[active_idx], reduced.model.upperPositionLimit[active_idx] - q[active_idx])))
                normal=max(fk[s]["palm_normal_error_deg"] for s in SIDES); pos=max(fk[s]["position_error_m"] for s in SIDES)
                row={"standoff_m":d,"box_rear_face_x_m":box_face_x,"pad_contact_x_m":pad_x,"contact_height_m":z,"half_separation_m":.17,"spin_rad":float(spin),"q_reduced":q,"optimizer_success":bool(opt.success),"optimizer_cost":float(2*opt.cost),"palm_normal_error_deg":normal,"position_error_m":pos,"joint_margin_min_rad":margin,**coll,"waist_pitch_command_requested_rad":float(waist_range[0]),"waist_pitch_command_mid_rad":float(.5*(waist_range[0]+waist_range[1])),"waist_pitch_command_high_rad":float(waist_range[1]),"base_height_command_m":.75}
                all_spin.append(row)
            valid=[r for r in all_spin if r["optimizer_success"] and r["position_error_m"]<=.010 and r["palm_normal_error_deg"]<=3.0 and not r["self_collision"] and r["minimum_nonpalm_clearance_m"]>=0.0 and r["joint_margin_min_rad"]>0.05]
            best=max(valid,key=lambda r:(r["minimum_nonpalm_clearance_m"],r["joint_margin_min_rad"])) if valid else min(all_spin,key=lambda r:(r["palm_normal_error_deg"],r["position_error_m"],-r["joint_margin_min_rad"]))
            # Re-solve the selected spin along the complete 30 mm -> 0 mm
            # approach.  The box remains fixed at its rear face; only the
            # physical pad target is translated along the canonical normal.
            approach=[]; qapproach=np.asarray(best["q_reduced"],dtype=float)
            for gap in (0.030, 0.020, 0.010, 0.000):
                qa, oa, fka = solve_candidate(pin, reduced, data, patches, qapproach, pad_x-gap, z, float(best["spin_rad"]), 0.0)
                ca = collision_clearance(pin, reduced, geom, gdata, data, qa, box_face_x)
                approach.append({"gap_m":gap,"optimizer_success":bool(oa.success),"position_error_m":max(fka[s]["position_error_m"] for s in SIDES),"palm_normal_error_deg":max(fka[s]["palm_normal_error_deg"] for s in SIDES),**ca})
                qapproach=qa
            approach_pass=all(x["optimizer_success"] and x["position_error_m"]<=.010 and x["palm_normal_error_deg"]<=3.0 and not x["self_collision"] and x["minimum_nonpalm_clearance_m"]>=0.0 for x in approach)
            best={**best,"candidate_id":f"D{d:.2f}_Z{z:.3f}","static_pass":bool(best in valid and approach_pass),"contact_pose_pass":bool(best in valid),"approach_pass":bool(approach_pass),"approach_sweep":approach,"spin_trials":all_spin}
            rows.append(best)
    # Make compact candidate table and preserve full q/IK provenance.
    dump(root/"static_template_sweep.json",{"schema":"S2H-Z_WHOLE_BODY_PUSH_TEMPLATE_V1","official_commit":OFFICIAL_COMMIT,"historical_sources":{"omnicontact_stats":str(STATS),"ergonomic_targets":str(ERG),"c1":str(STAND_SEED)},"standoffs_m":standoffs,"contact_heights_m":heights,"pad_to_box_rear_offset_m":PAD_TO_BOX_REAR_M,"half_separation_m":.17,"orientation_constraint":"PALMAR_FACE normal +x only; spin free and selected by clearance","waist_pitch_range_rad":waist_range,"waist_pitch_effective_in_official_config":bool(abs(waist_range[1]-waist_range[0])>1e-12),"base_height_command_m":.75,"box_dimensions_m":BOX,"candidates":rows,"static_pass_count":sum(bool(r["static_pass"]) for r in rows),"training_started":False})
    with (root/"static_template_sweep.csv").open("w",newline="") as f:
        cols=["candidate_id","standoff_m","contact_height_m","half_separation_m","spin_rad","static_pass","palm_normal_error_deg","position_error_m","minimum_nonpalm_clearance_m","joint_margin_min_rad","self_collision","nonpalm_offender","waist_pitch_command_mid_rad","base_height_command_m"]
        w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows({k:r.get(k) for k in cols} for r in rows)
    # Best static candidate is consumed by the dynamic stage; no claim of
    # dynamic qualification is made here.
    passing=[r for r in rows if r["static_pass"]]
    best=max(passing,key=lambda r:(r["minimum_nonpalm_clearance_m"],r["joint_margin_min_rad"])) if passing else None
    dump(root/"STATIC_BEST.json",best or {"status":"NO_STATIC_PASS"})
    print(json.dumps({"run_root":str(root),"static_pass_count":len(passing),"best_candidate":None if best is None else {k:best.get(k) for k in ("candidate_id","standoff_m","contact_height_m","half_separation_m","spin_rad","palm_normal_error_deg","minimum_nonpalm_clearance_m","joint_margin_min_rad")},"waist_pitch_range_rad":waist_range,"waist_pitch_effective":bool(abs(waist_range[1]-waist_range[0])>1e-12)},indent=2))


if __name__ == "__main__": main()
