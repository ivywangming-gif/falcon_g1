#!/usr/bin/env python3
"""Static S1 asset/reset contract.

The contract reads the audited full-hand geometry and the accepted collision-free
Z0.720/S0.240/T9 posture.  It does not search poses or modify the scientific
scene.  The real box is placed 10 mm beyond the audited full-hand leading
surface, which is the frozen S1 contact semantic.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
URDF = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/data/robots/g1/g1_29dof_fakehand.urdf")
USD = REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd"
ONNX = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/sim2real/models/falcon/g1_29dof.onnx")
STATIC_AUDIT = RUNS / "b2r_contact_geometry_closure_20260812_104500/full_hand_first_contact_audit.json"
USD_COLLISION = RUNS / "cp2a8_precontact_collision_gate_20260806_120436/usd_collision_geometry/usd_collision_geometry.json"
FROZEN_STANDOFF = 0.19599676778985733
BOX_DIMS = [1.40, 0.70, 0.80]
BOX_MASS = 5.0
BOX_FRICTION = 0.15
ALLOWED = {"left_rubber_hand": "shape_0030", "right_rubber_hand": "shape_0038"}
FORBIDDEN_RE = re.compile(r"wrist|forearm|elbow|shoulder|torso|pelvis|hip|knee|ankle|leg|foot|shin|thigh", re.I)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    args = parser.parse_args()
    root = args.run_root.resolve()
    try:
        missing = [str(p) for p in (URDF, USD, ONNX, STATIC_AUDIT, USD_COLLISION) if not p.is_file()]
        if missing:
            raise RuntimeError(f"S1_CONTRACT_ASSET_MISSING:{missing}")
        urdf_text = URDF.read_text()
        links = set(re.findall(r'<link\s+name="([^"]+)"', urdf_text))
        audit = json.loads(STATIC_AUDIT.read_text())
        candidate = next((x for x in audit["all_candidates"] if x.get("candidate_id") == "Z0p720_S0p240_T9p0"), None)
        if candidate is None:
            raise RuntimeError("S1_RESET_CANDIDATE_MISSING")
        required_flags = ("self_collision_pass", "joint_limits_pass", "standoff_pass", "nonpalm_box_clearance_pass", "static_hard_pass_excluding_palm_first")
        if not all(bool(candidate.get(k)) for k in required_flags):
            raise RuntimeError(f"S1_RESET_CANDIDATE_STATIC_SAFETY_FAIL:{[(k, candidate.get(k)) for k in required_flags]}")
        collision = json.loads(USD_COLLISION.read_text())
        shape_rows = {row.get("link_name"): row for row in collision.get("shapes", [])}
        shape_checks = {}
        for link, shape in ALLOWED.items():
            if link not in links or shape_rows.get(link, {}).get("shape_id") != shape:
                raise RuntimeError(f"S1_ALLOWED_HAND_ASSET_MAPPING_FAIL:{link}:{shape}")
            source = str(shape_rows[link].get("source_prim", ""))
            if link not in source:
                raise RuntimeError(f"S1_ALLOWED_HAND_SOURCE_PRIM_FAIL:{link}:{source}")
            shape_checks[link] = {"link": link, "shape_id": shape, "source_prim": source, "is_urdf_link": True}
        forbidden_links = sorted(name for name in links if FORBIDDEN_RE.search(name) and name not in ALLOWED)
        if not forbidden_links:
            raise RuntimeError("S1_FORBIDDEN_LINK_SET_EMPTY")
        full_hand_x = {side: float(candidate["full_hand"][side]["full_hand_front"]["global_leading_point_world_m"][0]) for side in ("left", "right")}
        rear_x = max(full_hand_x.values()) + 0.010
        old_rear_x = float(candidate["palm"]["left"]["target_box_rear_contact_xyz_world_m"][0])
        standoff = float(candidate["feet_box_standoff_m"]) + (rear_x - old_rear_x)
        reset = {
            "candidate_id": candidate["candidate_id"],
            "q29_official": candidate["q29"],
            "root_position_m": candidate["root_position_m"],
            "root_rotation_wxyz": candidate["root_rotation_wxyz"],
            "box_rear_plane_x_m": rear_x,
            "box_center_m": [rear_x + BOX_DIMS[0] / 2.0, 0.0, BOX_DIMS[2] / 2.0],
            "full_hand_leading_x_m": full_hand_x,
            "full_hand_outside_gap_m": {side: rear_x - value for side, value in full_hand_x.items()},
            "feet_box_standoff_m": standoff,
            "source": str(STATIC_AUDIT),
            "source_sha256": sha256(STATIC_AUDIT),
            "no_exact_overlap": True,
        }
        reset_pass = bool(
            min(reset["full_hand_outside_gap_m"].values()) >= 0.009
            and standoff >= FROZEN_STANDOFF
            and candidate["self_collision_pass"]
            and candidate["nonpalm_box_clearance_pass"]
        )
        contract = {
            "stage": "PUSH_FALCON_S1",
            "CONTACT_ASSET_CONTRACT": "PASS",
            "RESET_CONTACT_GEOMETRY": "PASS" if reset_pass else "FAIL",
            "allowed_end_effector_links": shape_checks,
            "forbidden_nonhand_link_policy": {
                "regex": FORBIDDEN_RE.pattern,
                "links": forbidden_links,
                "hard_gate": True,
                "termination": "ILLEGAL_BOX_CONTACT",
            },
            "box": {
                "dimensions_m": BOX_DIMS,
                "mass_kg": BOX_MASS,
                "friction": BOX_FRICTION,
                "dynamic": True,
                "collision": True,
                "kinematic": False,
                "attach": False,
                "ghost": False,
                "synthetic_ee_force": False,
            },
            "feet_standoff_min_m": FROZEN_STANDOFF,
            "reset": reset,
            "provenance": {
                "urdf": str(URDF), "urdf_sha256": sha256(URDF),
                "usd": str(USD), "usd_sha256": sha256(USD),
                "collision_metadata": str(USD_COLLISION), "collision_metadata_sha256": sha256(USD_COLLISION),
                "official_onnx": str(ONNX), "official_onnx_sha256": sha256(ONNX),
            },
        }
        write_json(root / "contact_contract.json", contract)
        write_json(root / "reset_contract.json", {"RESET_CONTACT_GEOMETRY": contract["RESET_CONTACT_GEOMETRY"], "reset": reset, "candidate_static_flags": {k: candidate.get(k) for k in required_flags}})
        print("CONTACT_ASSET_CONTRACT=PASS")
        print(f"RESET_CONTACT_GEOMETRY={contract['RESET_CONTACT_GEOMETRY']}")
        print(f"BOX_REAR_PLANE_X_M={rear_x:.9f}")
        return 0 if reset_pass else 2
    except Exception as exc:
        write_json(root / "contact_contract.json", {"stage": "PUSH_FALCON_S1", "CONTACT_ASSET_CONTRACT": "FAIL", "error": str(exc)})
        print(f"CONTACT_ASSET_CONTRACT=FAIL:{exc}")
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
