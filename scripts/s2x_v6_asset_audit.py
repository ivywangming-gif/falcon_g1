#!/usr/bin/env python3
"""Static USD transform/bounds audit for the V6 sphere attachment.

This opens the asset only; it does not instantiate a robot or step physics.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument("--usd", type=Path, required=True)
args = parser.parse_args()
app = AppLauncher(headless=True, enable_cameras=False).app

from pxr import Gf, Usd, UsdGeom

stage = Usd.Stage.Open(str(args.usd), load=Usd.Stage.LoadAll)
if not stage:
    raise RuntimeError("USD_OPEN_FAILED")
cache = UsdGeom.XformCache(Usd.TimeCode.Default())
print("metersPerUnit", UsdGeom.GetStageMetersPerUnit(stage))
for root in ("/g1_29dof/left_wrist_yaw_link", "/g1_29dof/right_wrist_yaw_link", "/g1_29dof/left_rubber_hand", "/g1_29dof/right_rubber_hand"):
    p = stage.GetPrimAtPath(root)
    print("PRIM", root, "valid", p.IsValid(), "type", p.GetTypeName(), "active", p.IsActive())
    if p.IsValid():
        print("  local", UsdGeom.Xformable(p).GetLocalTransformation())
        print("  world", cache.GetLocalToWorldTransform(p))
        for c in p.GetChildren():
            print("  child", c.GetPath(), c.GetTypeName(), c.IsActive())
for p in stage.Traverse():
    s = str(p.GetPath())
    if any(x in s for x in ("wrist", "rubber_hand", "SpherePusher")):
        attrs = {}
        for n in ("radius", "xformOp:translate", "physics:collisionEnabled"):
            a = p.GetAttribute(n)
            if a and a.HasAuthoredValue(): attrs[n] = str(a.Get())
        print("NODE", s, p.GetTypeName(), "active", p.IsActive(), attrs)
        if p.GetTypeName() in ("Mesh", "Sphere", "Cylinder"):
            try:
                b = UsdGeom.Boundable(p)
                print("  world_bound", b.ComputeWorldBound(cache).GetRange())
            except Exception as e:
                print("  bound_error", type(e).__name__, str(e))
app.close()
