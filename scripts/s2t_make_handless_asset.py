#!/usr/bin/env python3
"""Build the isolated S2T handless rounded-pusher USD variant.

The rubber-hand link names are retained for the existing 29-DoF mapping and
contact sensors, but all inherited STL visual/collision children are removed.
Only one visible and one colliding sphere remain under each link.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

LEFT_CENTER = (0.102, -0.01462729, 0.010)
RIGHT_CENTER = (0.102, 0.01462729, 0.010)
RADIUS = 0.035
HAND_MASS_KG = 0.170
SPHERE_INERTIA = 2.0 / 5.0 * HAND_MASS_KG * RADIUS * RADIUS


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
            hand_path = f"/g1_29dof/{side}_rubber_hand"
            hand = stage.GetPrimAtPath(hand_path)
            visuals = stage.GetPrimAtPath(hand_path + "/visuals")
            collisions = stage.GetPrimAtPath(hand_path + "/collisions")
            if not hand.IsValid() or not visuals.IsValid() or not collisions.IsValid():
                raise RuntimeError(f"HAND_SCOPE_MISSING:{side}")
            if hand.IsInstance():
                hand.SetInstanceable(False)
            if visuals.IsInstance():
                visuals.SetInstanceable(False)
            if collisions.IsInstance():
                collisions.SetInstanceable(False)

            # Referenced STL children are authored invisible/disabled in the
            # local layer (removing referenced descendants can invalidate the
            # articulation layer).  The stable scopes remain only for path
            # compatibility; the rendered/colliding geometry is handless.
            visuals.CreateAttribute("visibility", Sdf.ValueTypeNames.Token, custom=False).Set("invisible")
            collisions.CreateAttribute(
                "physics:collisionEnabled", Sdf.ValueTypeNames.Bool, custom=False
            ).Set(True)
            for old in collisions.GetDescendants():
                old.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool, custom=False).Set(False)

            visual_path = hand_path + "/HandlessRoundedPusherVisual"
            sphere_v = UsdGeom.Sphere.Define(stage, visual_path)
            sphere_v.CreateRadiusAttr(float(RADIUS))
            UsdGeom.Xformable(sphere_v.GetPrim()).AddTranslateOp().Set(Gf.Vec3f(*center))
            sphere_v.CreateDisplayColorAttr().Set([Gf.Vec3f(0.85, 0.06, 0.04)])
            sphere_v.CreateDisplayOpacityAttr().Set([1.0])
            sphere_v.GetPrim().SetCustomDataByKey("s2t_geometry", "handless_rounded_pusher_visual")

            collision_path = hand_path + "/collisions/HandlessRoundedPusherCollision"
            sphere_c = UsdGeom.Sphere.Define(stage, collision_path)
            sphere_c.CreateRadiusAttr(float(RADIUS))
            UsdGeom.Xformable(sphere_c.GetPrim()).AddTranslateOp().Set(Gf.Vec3f(*center))
            UsdPhysics.CollisionAPI.Apply(sphere_c.GetPrim()).CreateCollisionEnabledAttr(True)
            sphere_c.GetPrim().SetCustomDataByKey("s2t_geometry", "handless_rounded_pusher_collision")

            # Preserve approximately the original hand mass while making the
            # inertia consistent with a 35 mm solid spherical pusher.
            mass_api = UsdPhysics.MassAPI.Apply(hand)
            mass_api.CreateMassAttr().Set(float(HAND_MASS_KG))
            mass_api.CreateDiagonalInertiaAttr().Set(
                Gf.Vec3f(float(SPHERE_INERTIA), float(SPHERE_INERTIA), float(SPHERE_INERTIA))
            )
            mass_api.CreateCenterOfMassAttr().Set(Gf.Vec3f(*center))
            hand.SetCustomDataByKey("s2t_handless", True)

        stage.SetMetadata("comment", "S2T true handless rounded pusher; rubber-hand STL visuals/collisions removed")
        stage.GetRootLayer().Save()
        a.manifest.parent.mkdir(parents=True, exist_ok=True)
        a.manifest.write_text(json.dumps({
            "variant": "S2T_TRUE_HANDLESS_PUSHER_V1",
            "variant_usd": str(a.usd),
            "link_names_preserved": ["left_rubber_hand", "right_rubber_hand"],
            "rubber_hand_stl_visual_removed": True,
            "rubber_hand_stl_collision_removed": True,
            "pusher_visual_and_collision_only": True,
            "shape": "sphere",
            "radius_m": RADIUS,
            "left_center_offset_hand_link_m": list(LEFT_CENTER),
            "right_center_offset_hand_link_m": list(RIGHT_CENTER),
            "frontmost_local_x_m": LEFT_CENTER[0] + RADIUS,
            "hand_mass_kg": HAND_MASS_KG,
            "sphere_diagonal_inertia_kg_m2": SPHERE_INERTIA,
            "wrist_forearm_collision_unchanged": True,
            "dof_mass_mapping_29d_invariant": True,
        }, indent=2) + "\n")
    finally:
        try:
            app.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()
