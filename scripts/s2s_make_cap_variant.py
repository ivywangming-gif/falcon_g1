#!/usr/bin/env python3
"""Build the single permitted S2S-B forward rounded-cap variant.

This is deliberately independent of the registered S2S sphere.  It copies no
source asset and only edits the caller-provided USD layer after the caller has
made an isolated copy.  Visuals, masses, joints, wrist/forearm collision and
PD mappings remain untouched.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LEFT_CENTER = (0.127, -0.01462729, 0.010)
RIGHT_CENTER = (0.127, 0.01462729, 0.010)
RADIUS = 0.035


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--usd", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    a = ap.parse_args()
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.Open(str(a.usd))
        if stage is None:
            raise RuntimeError(f"USD_OPEN_FAILED:{a.usd}")
        stage.Load()
        for side, center in (("left", LEFT_CENTER), ("right", RIGHT_CENTER)):
            hand = stage.GetPrimAtPath(f"/g1_29dof/{side}_rubber_hand")
            collisions = stage.GetPrimAtPath(f"/g1_29dof/{side}_rubber_hand/collisions")
            visuals = stage.GetPrimAtPath(f"/g1_29dof/{side}_rubber_hand/visuals")
            if not hand.IsValid() or not collisions.IsValid() or not visuals.IsValid():
                raise RuntimeError(f"HAND_SCOPE_MISSING:{side}")
            if hand.IsInstance():
                hand.SetInstanceable(False)
            if collisions.IsInstance():
                collisions.SetInstanceable(False)
            collisions.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool, custom=False).Set(False)
            path = f"/g1_29dof/{side}_rubber_hand/collisions/RoundedFistForwardCap"
            if stage.GetPrimAtPath(path).IsValid():
                stage.RemovePrim(path)
            sphere = UsdGeom.Sphere.Define(stage, path)
            sphere.CreateRadiusAttr(float(RADIUS))
            UsdGeom.Xformable(sphere.GetPrim()).AddTranslateOp().Set(Gf.Vec3f(*map(float, center)))
            UsdPhysics.CollisionAPI.Apply(sphere.GetPrim()).CreateCollisionEnabledAttr(True)
            sphere.GetPrim().SetCustomDataByKey("s2s_geometry", "rounded_fist_forward_cap")
        stage.SetMetadata("comment", "S2S-B one permitted forward rounded-cap variant; source asset unchanged")
        stage.GetRootLayer().Save()
        payload = {
            "variant": "S2S_B_FORWARD_ROUNDED_CAP_V1",
            "variant_usd": str(a.usd),
            "shape": "sphere_rounded_cap",
            "radius_m": RADIUS,
            "left_center_offset_hand_link_m": list(LEFT_CENTER),
            "right_center_offset_hand_link_m": list(RIGHT_CENTER),
            "frontmost_x_m": LEFT_CENTER[0] + RADIUS,
            "registered_s2s_frontmost_x_m": 0.132,
            "forward_surface_shift_m": (LEFT_CENTER[0] + RADIUS) - 0.132,
            "wrist_forearm_collision_unchanged": True,
            "visual_mesh_unchanged": True,
            "dof_mass_pd_mapping_unchanged": True,
            "design_rationale": "front surface moved exactly 30 mm in +x; center shift 25 mm and radius increase 5 mm, below exaggerated reach; nominal wrist-yaw local front is 0.0415 m plus hand-joint offset 0.0415 m, so cap has >30 mm forward lead.",
        }
        a.manifest.parent.mkdir(parents=True, exist_ok=True)
        a.manifest.write_text(json.dumps(payload, indent=2) + "\n")
    finally:
        try:
            app.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
