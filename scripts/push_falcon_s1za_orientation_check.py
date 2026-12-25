#!/usr/bin/env python3
"""Offline quaternion verification for the S1Z-A recovered 39-body map."""
from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

MAP = np.asarray((0, 3, 6, 9, 13, 17, 1, 4, 7, 10, 14, 18, 2, 5, 8, 11, 15, 19, 21, 23, 25, 27, 12, 16, 20, 22, 24, 26, 28))


def rotation(q):
    q = np.asarray(q, dtype=np.float64); q /= max(np.linalg.norm(q), 1.e-12)
    w, x, y, z = q
    return np.asarray(((1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)), (2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)), (2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y))))


def parse():
    p = argparse.ArgumentParser(); p.add_argument("--data-root", type=Path, required=True); p.add_argument("--run-root", type=Path, required=True); return p.parse_args()


def main():
    import pinocchio as pin
    args = parse(); contract = json.loads((args.run_root / "s1za_dataset_contract.json").read_text())
    by_body = {int(k): v for k, v in contract["body_order"]["body_index_to_link"].items()}
    model = pin.buildModelFromUrdf(str(args.data_root / "assets/g1/g1_29dof.urdf"), pin.JointModelFreeFlyer())
    files = sorted(glob.glob(str(args.data_root / "npz/box/case2_push/*.npz")))
    angles = {body: [] for body in by_body}
    for file in [files[i] for i in np.linspace(0, len(files)-1, 4, dtype=int)]:
        with np.load(file, allow_pickle=False) as source:
            for frame in (0, len(source["joint_pos"])//2, len(source["joint_pos"])-1):
                q = np.zeros(model.nq); q[:3] = source["body_pos_w"][frame, 0]; q[3:7] = source["body_quat_w"][frame, 0][[1,2,3,0]]; q[7:] = source["joint_pos"][frame][MAP]
                data = model.createData(); pin.forwardKinematics(model, data, q); pin.updateFramePlacements(model, data)
                for body, link in by_body.items():
                    observed = rotation(source["body_quat_w"][frame, body]); expected = data.oMf[model.getFrameId(link)].rotation
                    angles[body].append(float(np.degrees(np.arccos(np.clip((np.trace(observed.T @ expected)-1.)*.5, -1., 1.)))))
    q0 = np.zeros(model.nq); q0[6] = 1.; data0 = model.createData(); pin.forwardKinematics(model, data0, q0); pin.updateFramePlacements(model, data0)
    pelvis = data0.oMf[model.getFrameId("pelvis")].rotation; torso = data0.oMf[model.getFrameId("torso_link")].rotation
    output = {"status": "PASS" if max(max(v) for v in angles.values()) <= .05 else "FAIL", "orientation_error_deg": {str(k): {"median": float(np.median(v)), "max": float(max(v)), "link": by_body[k]} for k,v in angles.items()}, "torso_neutral_rotation_relative_pelvis": (pelvis.T @ torso).tolist(), "meaning": "body_quat_w validates the same URDF link frame as body_pos_w; neutral torso relative rotation can remove link-frame mounting offset before anatomical pitch extraction"}
    (args.run_root / "s1za_orientation_validation.json").write_text(json.dumps(output, indent=2, sort_keys=True) + "\n")
    print("S1ZA_ORIENTATION=" + output["status"])
    return 0 if output["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
