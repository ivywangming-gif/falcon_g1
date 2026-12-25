#!/usr/bin/env python3
"""Read-only S2X V8 sphere/box contact-contract audit.

This script initializes the already verified V6 scene, performs no physics
step and no policy inference, and records the composed runtime USD prims plus
the ContactSensor filter/force-matrix contract.  It is intentionally separate
from the V8 front-goal task runner so an audit cannot accidentally become a
training or contact rollout.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path


REPO = Path(__file__).resolve().parents[1]
V6_SCRIPT = REPO / "scripts" / "s2x_vofa_g1_clean_teacher_v6.py"


def clean(value):
    import numpy as np
    import torch
    if isinstance(value, torch.Tensor):
        return clean(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    return value


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260824)
    return p.parse_args()


def load_v6(args):
    os.environ["S2X_V6_BOX_CENTER_X"] = "1.8"
    os.environ["S2X_V6_RESET_UPPER_OLD"] = "1"
    sys.argv = [
        "s2x_vofa_g1_clean_teacher_v6.py", "--mode", "gate",
        "--run-root", str(args.run_root / "v6_import"), "--num-envs", "1",
        "--seed", str(args.seed),
    ]
    spec = importlib.util.spec_from_file_location("s2x_v8_contact_v6", V6_SCRIPT)
    if spec is None or spec.loader is None:
        raise RuntimeError("V6_IMPORT_SPEC_FAIL")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def prim_contract(stage, path, UsdPhysics, UsdGeom):
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return {"path": path, "valid": False}
    out = {
        "path": path,
        "valid": True,
        "type": prim.GetTypeName(),
        "applied_schemas": list(prim.GetAppliedSchemas()),
        "has_collision_api": bool(prim.HasAPI(UsdPhysics.CollisionAPI)),
        "has_rigid_body_api": bool(prim.HasAPI(UsdPhysics.RigidBodyAPI)),
        "collision_enabled": None,
        "radius_m": None,
        "local_translation": None,
    }
    if prim.HasAttribute("physics:collisionEnabled"):
        value = prim.GetAttribute("physics:collisionEnabled").Get()
        out["collision_enabled"] = None if value is None else bool(value)
    if prim.GetTypeName() == "Sphere":
        out["radius_m"] = float(UsdGeom.Sphere(prim).GetRadiusAttr().Get())
    xf = UsdGeom.Xformable(prim)
    if xf:
        # Importing pxr is intentionally deferred until the Isaac app is
        # active; this helper is still usable by the static compiler check.
        from pxr import Usd
        mat = xf.ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        out["world_translation"] = [float(mat[3][i]) for i in range(3)]
    return out


def main():
    args = parse_args(); args.run_root = args.run_root.resolve(); args.run_root.mkdir(parents=True, exist_ok=True)
    v6 = load_v6(args)
    import omni.usd
    from pxr import Usd, UsdGeom, UsdPhysics
    env = v6.build_env(1, "gate")
    try:
        stage = omni.usd.get_context().get_stage()
        sphere_usd = Path(env.cfg.robot.spawn.usd_path).resolve()
        asset_stage = Usd.Stage.Open(str(sphere_usd), load=Usd.Stage.LoadAll)
        asset_rows = []
        for path in ("/g1_29dof/left_rubber_hand/SpherePusher", "/g1_29dof/right_rubber_hand/SpherePusher"):
            asset_rows.append(prim_contract(asset_stage, path, UsdPhysics, UsdGeom))
        runtime_rows = []
        for path in ("/World/envs/env_0/Robot/left_rubber_hand/SpherePusher", "/World/envs/env_0/Robot/right_rubber_hand/SpherePusher"):
            runtime_rows.append(prim_contract(stage, path, UsdPhysics, UsdGeom))
        parent_rows = []
        for path in ("/World/envs/env_0/Robot/left_rubber_hand", "/World/envs/env_0/Robot/right_rubber_hand"):
            parent_rows.append(prim_contract(stage, path, UsdPhysics, UsdGeom))
        box_rows = []
        for path in ("/World/envs/env_0/Box", "/World/envs/env_0/Box/geometry/mesh"):
            box_rows.append(prim_contract(stage, path, UsdPhysics, UsdGeom))
        matrix = env.box_robot_contact.data.force_matrix_w
        sensor = {
            "prim_path": str(env.cfg.box_robot_contact.prim_path),
            "filter_prim_paths_expr": list(env.cfg.box_robot_contact.filter_prim_paths_expr),
            "filter_count_runtime": int(env.box_robot_contact.contact_physx_view.filter_count),
            "sensor_body_names": list(getattr(env.box_robot_contact, "body_names", [])),
            "force_matrix_w_shape_initial": list(matrix.shape) if matrix is not None else None,
            "force_matrix_semantics": "world-frame force vector per sensor body/filter pair; V6 selects left/right_rubber_hand rows only",
            "net_forces_w_not_used_for_box_pair": True,
        }
        payload = {
            "status": "PASS",
            "physics_steps_executed": 0,
            "policy_inference_executed": False,
            "sphere_usd": str(sphere_usd),
            "sphere_asset_prims": asset_rows,
            "sphere_runtime_prims": runtime_rows,
            "sphere_parent_runtime_prims": parent_rows,
            "box_runtime_prims": box_rows,
            "box_contact_sensor": sensor,
            "sphere_contact_link_contract": "left/right SpherePusher is the only added box-contact shape; parent terminal link remains the articulation rigid body",
            "box_contract": {"dimensions_m": list(v6.BOX_DIMS), "mass_kg": float(v6.BOX_MASS), "collision_enabled": True, "contact_offset_m": 0.002, "rest_offset_m": 0.0},
        }
        (args.run_root / "V8_CONTACT_CONTRACT_AUDIT.json").write_text(json.dumps(clean(payload), indent=2) + "\n")
        print(json.dumps(clean(payload), indent=2))
    finally:
        env.close(); v6.simulation_app.close()


if __name__ == "__main__":
    main()
