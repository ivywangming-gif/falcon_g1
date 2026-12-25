#!/usr/bin/env python3
"""Materialize calibrated physical-palm FK targets for the V2 alpha grid.

This is a finite FK calculation over the already accepted q0->Z072_BETA06
interpolation. It performs no IK, search, simulation rollout, or training.
The emitted target coordinates are pelvis-relative in x/y and absolute world z
for the task reward; the raw FK values remain alongside them for provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
URDF = FALCON / "humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf"
POSTURE = Path(
    "/root/autodl-tmp/robotics/runs/stage_a0_final_pushing_posture_selection_20260809_063251/"
    "stage_a0_final_pushing_posture_selection.json"
)
FRAME = Path(
    "/root/autodl-tmp/robotics/runs/cp2b_physical_palm_frame_calibration_20260807_040343/"
    "physical_palm_frame.json"
)
DEFAULT_Q = np.asarray(
    [-0.1, 0.0, 0.0, 0.3, -0.2, 0.0, -0.1, 0.0, 0.0, 0.3, -0.2, 0.0, 0.0, 0.0, 0.0]
    + [0.0] * 14,
    dtype=np.float64,
)
ALPHA_GRID = np.asarray((0.0, 0.10, 0.25, 0.50, 0.75, 1.0), dtype=np.float64)
FINAL_TARGET_XY = np.asarray(((0.2733273968109406, 0.18), (0.27312493547623695, -0.18)), dtype=np.float64)
FINAL_TARGET_Z = 0.72


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def unit(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float64)
    return value / max(float(np.linalg.norm(value)), 1.0e-12)


def load_upper() -> np.ndarray:
    payload = json.loads(POSTURE.read_text())
    for entry in payload["ranked_candidates"]:
        candidate = entry.get("candidate", entry)
        if candidate.get("candidate_id") == "Z072_BETA06":
            result = np.asarray(candidate["upper_q_14d"], dtype=np.float64)
            if result.shape != (14,):
                raise RuntimeError("Z072_BETA06_UPPER_SHAPE_INVALID")
            return result
    raise RuntimeError("Z072_BETA06_NOT_FOUND")


def load_patches() -> dict[str, dict[str, np.ndarray]]:
    payload = json.loads(FRAME.read_text())
    result = {}
    for side in ("left", "right"):
        frame = np.asarray(payload[side]["frame_from_link"], dtype=np.float64).copy()
        frame[:, 0] *= -1.0
        frame[:, 1] *= -1.0
        result[side] = {
            "offset": np.asarray(payload[side]["p_palm_local"], dtype=np.float64),
            "frame": frame,
        }
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    if not URDF.is_file() or not POSTURE.is_file() or not FRAME.is_file():
        raise RuntimeError("V2_FK_PROVENANCE_INPUT_MISSING")

    import pinocchio as pin

    model = pin.buildModelFromUrdf(str(URDF))
    if model.nq != 29:
        raise RuntimeError(f"PINOCCHIO_Q_DIM_UNEXPECTED:{model.nq}")
    data = model.createData()
    upper = load_upper()
    patches = load_patches()
    frame_ids = {
        side: model.getFrameId(f"{side}_rubber_hand") for side in ("left", "right")
    }
    pelvis_id = model.getFrameId("pelvis")
    raw_fk_xyz, raw_fk_normal, raw_fk_distal, raw_q = [], [], [], []
    target_normal, target_distal = [], []
    for alpha in ALPHA_GRID:
        q = DEFAULT_Q.copy()
        q[14] = alpha * np.deg2rad(6.0)
        q[15:] = alpha * upper
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        pelvis = data.oMf[pelvis_id].translation.copy()
        xyz_sides, normal_sides, distal_sides = [], [], []
        for side in ("left", "right"):
            hand = data.oMf[frame_ids[side]]
            anchor = hand.translation + hand.rotation @ patches[side]["offset"]
            normal = hand.rotation @ patches[side]["frame"][:, 0]
            distal = hand.rotation @ patches[side]["frame"][:, 2]
            xyz_sides.append(anchor - pelvis)
            normal_sides.append(unit(normal))
            distal_sides.append(unit(distal))
        raw_fk_xyz.append(np.asarray(xyz_sides))
        raw_fk_normal.append(np.asarray(normal_sides))
        raw_fk_distal.append(np.asarray(distal_sides))
        raw_q.append(q)

        if np.isclose(alpha, 1.0):
            target_normal.append(np.tile(np.asarray([1.0, 0.0, 0.0]), (2, 1)))
            target_distal.append(np.tile(np.asarray([0.0, 0.0, -1.0]), (2, 1)))
        else:
            target_normal.append(np.asarray(normal_sides))
            target_distal.append(np.asarray(distal_sides))

    raw_fk_xyz_array = np.asarray(raw_fk_xyz)
    # Pin the fixed-base URDF FK trajectory to the accepted calibrated static
    # alpha=1 endpoint. Only relative FK changes across alpha are reused:
    # the URDF base-origin height is not the IsaacLab world-frame height.
    # This yields pelvis-relative x/y and an explicit world-z path whose final
    # value is exactly 0.72 m, instead of accidentally treating pelvis_z-0.03
    # as a world target.
    target_xyz = raw_fk_xyz_array - raw_fk_xyz_array[-1][None, :, :]
    target_xyz[:, :, 0:2] += FINAL_TARGET_XY[None, :, :]
    target_xyz[:, :, 2] += FINAL_TARGET_Z

    output = {
        "status": "PASS",
        "alpha_grid": ALPHA_GRID,
        "q_interpolation": "q(alpha)=q0+alpha*(Z072_BETA06-q0), waist=alpha*6deg",
        "raw_fk_q_29d": np.asarray(raw_q),
        "raw_fk_anchor_xyz_pelvis_relative_m": raw_fk_xyz_array,
        "raw_fk_normal_pelvis_frame": np.asarray(raw_fk_normal),
        "raw_fk_distal_pelvis_frame": np.asarray(raw_fk_distal),
        "target_xyz_world": np.asarray(target_xyz),
        "target_normal_world_at_zero_heading": np.asarray(target_normal),
        "target_distal_world_at_zero_heading": np.asarray(target_distal),
        "final_target_contract": {
            "world_z_m": FINAL_TARGET_Z,
            "left_xy_pelvis_frame_m": FINAL_TARGET_XY[0],
            "right_xy_pelvis_frame_m": FINAL_TARGET_XY[1],
            "normal_world": [1.0, 0.0, 0.0],
            "distal_world": [0.0, 0.0, -1.0],
        },
        "endpoint_registration": {
            "method": "relative fixed-base FK displacement registered to accepted calibrated alpha=1 endpoint",
            "reason": "the Pinocchio fixed-base URDF origin is not the IsaacLab world root-height origin",
            "registered_alpha": 1.0,
            "registered_target_xyz": [
                [float(FINAL_TARGET_XY[0, 0]), float(FINAL_TARGET_XY[0, 1]), FINAL_TARGET_Z],
                [float(FINAL_TARGET_XY[1, 0]), float(FINAL_TARGET_XY[1, 1]), FINAL_TARGET_Z],
            ],
        },
        "provenance": {
            "urdf": str(URDF), "urdf_sha256": sha256(URDF),
            "posture_source": str(POSTURE), "posture_sha256": sha256(POSTURE),
            "calibration": str(FRAME), "calibration_sha256": sha256(FRAME),
            "method": "finite calibrated physical-palm Pinocchio FK; no IK/search/training",
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2, sort_keys=True, default=lambda value: value.tolist() if isinstance(value, np.ndarray) else value) + "\n")
    print(json.dumps({"output": str(args.output), "status": "PASS", "sha256": sha256(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
