#!/usr/bin/env python3
"""Inspect the current composed G1 physics payload with Isaac Sim PXR bindings."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
for path in (REPO / "src", REPO / "scripts", FALCON):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))
parser = argparse.ArgumentParser()
parser.add_argument("--out", required=True, type=Path)
args = parser.parse_args()
args.out.parent.mkdir(parents=True, exist_ok=True)

old_argv = list(sys.argv)
sys.argv = [str(REPO / "scripts/push_falcon_s1p_worker.py"), "--mode", "architecture_smoke", "--run-root", str(args.out.parent / "_bootstrap"), "--seed-config", str(args.out.parent / "_seed.json"), "--recipe-config", str(args.out.parent / "_recipe.json"), "--posture", "P1", "--recipe", "A", "--num-envs", "1"]
# Only the Isaac app is needed; avoid S1P argument file validation by importing
# the app launcher directly first, then use its active PXR bindings.
try:
    from isaaclab.app import AppLauncher
    launcher = AppLauncher({"headless": True})
    app = launcher.app
finally:
    sys.argv = old_argv

try:
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics
    top = (REPO / ".cache/cp1_13r/g1_usd/g1_29dof_fakehand.usd").resolve()
    stage = Usd.Stage.Open(str(top))
    relevant = ("pelvis_contour_link", "torso_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_rubber_hand", "right_rubber_hand", "left_wrist_pitch_link", "right_wrist_pitch_link", "left_wrist_roll_link", "right_wrist_roll_link")
    rows, filtered = [], []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        link = next((name for name in relevant if f"/{name}/" in path), None)
        if link is None or "/colliders/" not in path:
            continue
        attrs = {attr.GetName(): str(attr.Get()) for attr in prim.GetAttributes()}
        pc = PhysxSchema.PhysxCollisionAPI(prim)
        xform = UsdGeom.Xformable(prim)
        matrix, _ = xform.GetLocalTransformation()
        rows.append({
            "link": link,
            "prim_path": path,
            "shape_type": prim.GetTypeName(),
            "applied_schemas": list(prim.GetAppliedSchemas()),
            "collision_enabled": attrs.get("physics:collisionEnabled"),
            "contact_offset_m": pc.GetContactOffsetAttr().Get(),
            "rest_offset_m": pc.GetRestOffsetAttr().Get(),
            "collision_approximation": attrs.get("physics:approximation"),
            "local_transform": [[float(matrix[i][j]) for j in range(4)] for i in range(4)],
            "authored_collision_contact_attributes": {key: val for key, val in attrs.items() if any(t in key.lower() for t in ("collision", "contact", "rest", "offset", "approx"))},
        })
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            filtered.append({"prim": path, "targets": [str(t) for t in UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()]})
    args.out.write_text(json.dumps({"status": "PASS", "source": str(top), "collision_prims": rows, "filtered_pairs": filtered, "note": "Opened through the current Isaac Sim PXR runtime. Null contact/rest values are un-authored and must not be replaced by a fabricated numeric threshold."}, indent=2, default=str) + "\n")
    print("S1ZD_STATIC_PAYLOAD_METADATA=PASS", len(rows))
finally:
    app.close()
