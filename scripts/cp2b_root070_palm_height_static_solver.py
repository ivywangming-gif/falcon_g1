#!/usr/bin/env python3
"""Run one per-height full-wrist static solve in the CasADi environment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts"), str(FALCON)]

import pinocchio as pin  # noqa: E402
from falcon_g1.cp1_policy import OFFICIAL_POLICY_JOINT_ORDER  # noqa: E402
from cp2b_fixed_palm_height_body_posture_sweep import (  # noqa: E402
    atomic_json,
    load_static_components,
    solve_height,
)


class HandThighDistanceChecker:
    def __init__(self, stable_full_official, settle_root, settle_quat):
        self.stable_full = np.asarray(stable_full_official, dtype=np.float64)
        self.root_position = np.asarray(settle_root, dtype=np.float64)
        w, x, y, z = map(float, settle_quat); self.root_rotation = np.asarray([[1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)], [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)], [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)]])
        if self.stable_full.shape != (29,):
            raise RuntimeError("STABLE_FULL_29D_REQUIRED")
        urdf = str(FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf")
        root = str(FALCON / "humanoidverse/data/robots/g1")
        self.model = pin.buildModelFromUrdf(urdf, pin.JointModelFreeFlyer())
        self.geom = pin.buildGeomFromUrdf(self.model, urdf, pin.COLLISION, [root])
        self.geom.addAllCollisionPairs()
        self.data = self.model.createData(); self.geom_data = self.geom.createData()
        self.q = np.zeros(self.model.nq, dtype=np.float64); self.q[6] = 1.0
        for name, value in zip(OFFICIAL_POLICY_JOINT_ORDER, self.stable_full):
            self.q[self.model.idx_qs[self.model.getJointId(name)]] = float(value)
        self.pairs = []
        for index, pair in enumerate(self.geom.collisionPairs):
            a = self.geom.geometryObjects[pair.first].name.lower(); b = self.geom.geometryObjects[pair.second].name.lower()
            hand_a = "rubber_hand" in a; hand_b = "rubber_hand" in b
            leg_a = any(token in a for token in ("hip", "knee")); leg_b = any(token in b for token in ("hip", "knee"))
            if (hand_a and leg_b) or (hand_b and leg_a): self.pairs.append((index, a, b))

    def distance(self, upper_q, palm_meshes):
        for name, value in zip(OFFICIAL_POLICY_JOINT_ORDER[15:], np.asarray(upper_q, dtype=np.float64)):
            self.q[self.model.idx_qs[self.model.getJointId(name)]] = float(value)
        pin.forwardKinematics(self.model, self.data, self.q)
        pin.updateFramePlacements(self.model, self.data)
        pin.updateGeometryPlacements(self.model, self.data, self.geom, self.geom_data, self.q)
        pin.computeDistances(self.model, self.data, self.geom, self.geom_data, self.q)
        choices = [(float(self.geom_data.distanceResults[i].min_distance), a, b) for i, a, b in self.pairs]
        distance, a, b = min(choices, key=lambda item: item[0])
        mesh_z = {}
        for side in ("left", "right"):
            frame = self.data.oMf[self.model.getFrameId(f"{side}_rubber_hand")]
            R = np.asarray(frame.rotation, dtype=np.float64); t = np.asarray(frame.translation, dtype=np.float64)
            points = np.asarray(palm_meshes[side]["points"], dtype=np.float64)
            world = points @ R.T + t
            world = world @ self.root_rotation.T + self.root_position
            mesh_z[side] = [float(world[:, 2].min()), float(world[:, 2].max())]
        mesh_pass = all(zrange[0] >= -1e-6 and zrange[1] <= 0.80 + 1e-6 for zrange in mesh_z.values())
        return {"hand_thigh_distance_m": distance, "hand_thigh_pair": [a, b], "palm_mesh_z_range_world_m": mesh_z, "palm_mesh_within_box_height_pass": mesh_pass, "hand_thigh_pass": bool(distance >= 0.02)}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--request", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--palm-height", type=float, required=True)
    parser.add_argument("--forward-grid", type=str, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_text())
    import cp2b_fixed_palm_height_body_posture_sweep as base
    base.PALM_HEIGHT_W = float(args.palm_height)
    base.FORWARD_GRID = tuple(float(x) for x in args.forward_grid.split(","))
    checker = HandThighDistanceChecker(request["stable_full_official"], request["settle_root"], request["settle_quat"])
    from cp2b_physical_palm_frame_calibration import load_meshes
    _, meshes = load_meshes()
    palm_meshes = {side: meshes[f"{side}_rubber_hand"] for side in ("left", "right")}
    cp3, search, patches, solver, solver_indices, rank1_q, bent_q = load_static_components()
    result = solve_height(
        float(request["height"]),
        np.asarray(request["settle_root"], dtype=np.float64),
        np.asarray(request["settle_quat"], dtype=np.float64),
        patches,
        solver,
        solver_indices,
        rank1_q,
        bent_q,
        cp3,
        search,
        np.asarray(request["stable_official"], dtype=np.float64),
    )
    for row in result["all_rows"]:
        gate = checker.distance(row["solver_q_14d"], palm_meshes)
        row.update(gate)
        reasons = []
        if not row.get("finite", False) or not row.get("solver", {}).get("success", False): reasons.append("SOLVER_OR_FINITE")
        if row.get("max_position_error_m", float("inf")) > 0.03: reasons.append("POSITION_RESIDUAL")
        if row.get("max_palm_normal_error_deg", float("inf")) > 7.0: reasons.append("PALM_NORMAL_OVER_7DEG")
        if row.get("max_distal_error_deg", float("inf")) > 7.0: reasons.append("DISTAL_OVER_7DEG")
        if not row.get("joint_limits_pass", False): reasons.append("JOINT_LIMITS")
        if row.get("self_collision", True): reasons.append("SELF_COLLISION")
        if not gate["hand_thigh_pass"]: reasons.append("HAND_THIGH_DISTANCE")
        if not gate["palm_mesh_within_box_height_pass"]: reasons.append("PALM_MESH_OUTSIDE_0P80M")
        row["root070_clearance_gate_reasons"] = reasons
        row["hard_gate_reasons"] = reasons
        row["static_hard_gate_pass"] = not reasons
    passing = [row for row in result["all_rows"] if row["static_hard_gate_pass"]]
    passing.sort(key=lambda row: (-row["x_B_m"], row["max_position_error_m"], row["max_palm_normal_error_deg"], row["max_distal_error_deg"]))
    result["static_pass_count"] = len(passing); result["selected"] = passing[0] if passing else None
    result["hard_gates"].update({"palm_normal_deg": 7.0, "distal_deg": 7.0, "position_m": 0.03, "hand_thigh_distance_m": 0.02, "palm_mesh_world_z_range_m": [0.0, 0.80]})
    result["physical_palm_mesh_height_range_m"] = {side: [0.0, 0.80] for side in ("left", "right")}
    atomic_json(args.output, result)
    print(f"STATIC_IK_COMPLETE height={request['height']:.2f} palm_height={args.palm_height:.2f} pass_count={result['static_pass_count']}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
