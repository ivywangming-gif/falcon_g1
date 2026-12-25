#!/usr/bin/env python3
"""Create the isolated S2S rounded-fist USD variant.

The source USD directory is copied before this script is called.  This file
only edits the copied top layer: visual hand meshes remain untouched, the
referenced hand collision branch is disabled, and one spherical collision
bumper is added under each hand collision scope.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


LEFT_CENTER = (0.102, -0.01462729, 0.010)
RIGHT_CENTER = (0.102, 0.01462729, 0.010)
RADIUS = 0.030


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--usd", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()

    # Isaac's USD Python bindings are initialized only after the app starts.
    from isaacsim import SimulationApp

    app = SimulationApp({"headless": True})
    try:
        from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

        stage = Usd.Stage.Open(str(args.usd))
        if stage is None:
            raise RuntimeError(f"USD_OPEN_FAILED:{args.usd}")
        stage.Load()

        # The source collision mesh is referenced below this Xform.  Disable
        # that branch while leaving the visual branch and all other links
        # unchanged.  The new sphere is an explicit child of the same rigid
        # hand body and therefore inherits its rigid-body dynamics.
        for side, center in (("left", LEFT_CENTER), ("right", RIGHT_CENTER)):
            hand = stage.GetPrimAtPath(f"/g1_29dof/{side}_rubber_hand")
            collisions = stage.GetPrimAtPath(f"/g1_29dof/{side}_rubber_hand/collisions")
            visuals = stage.GetPrimAtPath(f"/g1_29dof/{side}_rubber_hand/visuals")
            if not hand.IsValid() or not collisions.IsValid() or not visuals.IsValid():
                raise RuntimeError(f"HAND_SCOPE_MISSING:{side}")
            # De-instance the referenced collision scope so this variant can author a local override.
            if hand.IsInstance():
                hand.SetInstanceable(False)
            if collisions.IsInstance():
                collisions.SetInstanceable(False)
            enabled = collisions.CreateAttribute(
                "physics:collisionEnabled", Sdf.ValueTypeNames.Bool, custom=False
            )
            enabled.Set(False)
            sphere_path = f"/g1_29dof/{side}_rubber_hand/collisions/RoundedFistBumper"
            # Remove a stale sphere if this script is rerun on the copied
            # variant; never touch the original asset.
            if stage.GetPrimAtPath(sphere_path).IsValid():
                stage.RemovePrim(sphere_path)
            sphere = UsdGeom.Sphere.Define(stage, sphere_path)
            sphere.CreateRadiusAttr(float(RADIUS))
            xform = UsdGeom.Xformable(sphere.GetPrim())
            xform.AddTranslateOp().Set(Gf.Vec3f(*map(float, center)))
            collision_api = UsdPhysics.CollisionAPI.Apply(sphere.GetPrim())
            collision_api.CreateCollisionEnabledAttr(True)
            # Keep the bumper in the same local frame as the hand link and
            # make the intent auditable in the layer itself.
            sphere.GetPrim().SetCustomDataByKey("s2s_geometry", "rounded_fist_bumper")

        stage.SetMetadata("comment", "S2S independent rounded-fist collision variant; original visual meshes retained")
        stage.GetRootLayer().Save()

        payload = {
            "variant_usd": str(args.usd),
            "source_visual_and_robot_asset": "trusted g1_29dof_fakehand USD copied without edits",
            "source_collision_disabled": {
                "left": "/g1_29dof/left_rubber_hand/collisions",
                "right": "/g1_29dof/right_rubber_hand/collisions",
            },
            "bumper_prim_paths": {
                "left": "/g1_29dof/left_rubber_hand/collisions/RoundedFistBumper",
                "right": "/g1_29dof/right_rubber_hand/collisions/RoundedFistBumper",
            },
            "radius_m": RADIUS,
            "center_offset_hand_link_m": {
                "left": list(LEFT_CENTER),
                "right": list(RIGHT_CENTER),
            },
            "frontmost_x_m": {"left": LEFT_CENTER[0] + RADIUS, "right": RIGHT_CENTER[0] + RADIUS},
            "wrist_forearm_collision_unchanged": True,
            "visual_mesh_unchanged": True,
            "dof_mass_pd_mapping_unchanged": True,
        }
        args.manifest.parent.mkdir(parents=True, exist_ok=True)
        args.manifest.write_text(json.dumps(payload, indent=2) + "\n")
    except BaseException as exc:
        error_path = args.manifest.with_suffix(args.manifest.suffix + ".error")
        error_path.write_text(repr(exc) + "\n")
        print(f"ERROR {exc!r}", flush=True)
        raise
    print(f"WROTE {args.manifest}", flush=True)


if __name__ == "__main__":
    main()
