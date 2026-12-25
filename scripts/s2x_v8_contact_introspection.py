#!/usr/bin/env python3
"""S2X V8 read-only runtime asset/contact contract and short preflight.

This script imports the already verified V6 lifecycle, but does not import a
teacher checkpoint or run PPO.  It introspects the composed USD/PhysX stage,
then performs one short official-command contact probe with the box placed in
front of the actual sphere endpoints.
"""
from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
V6_SCRIPT = REPO / "scripts/s2x_vofa_g1_clean_teacher_v6.py"


def args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260824)
    p.add_argument("--seconds", type=float, default=3.0)
    return p.parse_args()


A = args()
A.run_root = A.run_root.resolve()
A.run_root.mkdir(parents=True, exist_ok=True)
os.environ["S2X_V6_RESET_UPPER_OLD"] = "1"
os.environ["S2X_V6_BOX_CENTER_X"] = "1.8"
sys.argv = ["s2x_vofa_g1_clean_teacher_v6.py", "--mode", "gate",
            "--run-root", str(A.run_root / "v6_import"), "--num-envs", "1",
            "--seed", str(A.seed)]


def clean(x):
    if hasattr(x, "detach"):
        return clean(x.detach().cpu().tolist())
    if isinstance(x, np.ndarray):
        return clean(x.tolist())
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (tuple, list)):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, float)):
        return float(x)
    if isinstance(x, (np.integer, int, bool)) or x is None or isinstance(x, str):
        return x
    return str(x)


def write(path: Path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(payload), indent=2, sort_keys=True) + "\n")


def prim_info(stage, path, UsdPhysics, PhysxSchema, UsdGeom):
    prim = stage.GetPrimAtPath(path)
    if not prim or not prim.IsValid():
        return {"path": path, "valid": False}
    def attr(prim_, name):
        a = prim_.GetAttribute(name)
        try:
            return clean(a.Get()) if a and a.IsValid() else None
        except Exception:
            return None
    info = {
        "path": path, "valid": True, "type_name": prim.GetTypeName(),
        "active": prim.IsActive(), "defined": prim.IsDefined(),
        "api_schemas": [str(x) for x in prim.GetAppliedSchemas()],
        "physics_collision_enabled": attr(prim, "physics:collisionEnabled"),
        "physics_approximation": attr(prim, "physics:approximation"),
        "translate": attr(prim, "xformOp:translate"),
        "scale": attr(prim, "xformOp:scale"),
        "radius": attr(prim, "radius"),
        "size": attr(prim, "size"),
    }
    try:
        info["collision_api"] = bool(prim.HasAPI(UsdPhysics.CollisionAPI))
        info["rigid_body_api"] = bool(prim.HasAPI(UsdPhysics.RigidBodyAPI))
        c = UsdPhysics.CollisionAPI.Get(stage, path)
        info["collision_contact_offset"] = attr(c.GetPrim(), "physics:contactOffset")
        info["collision_rest_offset"] = attr(c.GetPrim(), "physics:restOffset")
        pxc = PhysxSchema.PhysxCollisionAPI.Get(stage, path)
        info["physx_collision_api"] = bool(pxc and pxc.GetPrim().IsValid())
    except Exception as exc:
        info["api_error"] = str(exc)
    try:
        xf = UsdGeom.Xformable(prim)
        info["local_to_world"] = clean(xf.ComputeLocalToWorldTransform(UsdGeom.TimeCode.Default()).GetRow(3))
    except Exception:
        pass
    return info


def collect_tree(stage, root, UsdPhysics, PhysxSchema, UsdGeom):
    out = []
    rp = stage.GetPrimAtPath(root)
    if not rp or not rp.IsValid():
        return out
    # pxr.Usd Prim has no GetDescendants method in Isaac Sim 5.x; use the
    # stage traversal and retain the requested subtree explicitly.
    prefix = root.rstrip("/") + "/"
    for p in stage.Traverse():
        if p != rp and not str(p.GetPath()).startswith(prefix):
            continue
        path = str(p.GetPath())
        if (p.GetTypeName() in ("Sphere", "Mesh", "Capsule", "Cube", "Xform")
                or p.HasAPI(UsdPhysics.CollisionAPI)
                or p.HasAPI(UsdPhysics.RigidBodyAPI)):
            out.append(prim_info(stage, path, UsdPhysics, PhysxSchema, UsdGeom))
    return out


def main():
    spec = importlib.util.spec_from_file_location("v6_v8_lifecycle", str(V6_SCRIPT))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    import torch
    import omni.usd
    from pxr import PhysxSchema, UsdGeom, UsdPhysics

    env = mod.build_env(1, "gate")
    stage = omni.usd.get_context().get_stage()
    robot_root = "/World/envs/env_0/Robot"
    box_root = "/World/envs/env_0/Box"
    tree = {
        "robot": collect_tree(stage, robot_root, UsdPhysics, PhysxSchema, UsdGeom),
        "box": collect_tree(stage, box_root, UsdPhysics, PhysxSchema, UsdGeom),
    }
    # Include every prim whose path contains pusher/hand/collider, even when
    # it is an instance type not covered by the type filter above.
    selected = []
    for p in stage.Traverse():
        s = str(p.GetPath()).lower()
        if any(k in s for k in ("spherepusher", "rubber_hand", "collider", "/box")):
            selected.append(prim_info(stage, str(p.GetPath()), UsdPhysics, PhysxSchema, UsdGeom))
    tree["selected_paths"] = selected
    tree["sensor_cfg"] = {
        "box_prim_path": str(mod.V6_SCRIPT if False else env.cfg.box_robot_contact.prim_path),
        "filter_prim_paths_expr": list(env.cfg.box_robot_contact.filter_prim_paths_expr),
        "max_contact_data_count_per_prim": int(env.cfg.box_robot_contact.max_contact_data_count_per_prim),
        "history_length": int(env.cfg.box_robot_contact.history_length),
        "update_period": float(env.cfg.box_robot_contact.update_period),
    }
    write(A.run_root / "RUNTIME_STAGE_CONTACT_CONTRACT.json", tree)

    # Probe actual matrix shape/rows before any movement.
    matrix0 = env._box_contact_matrix()[0].detach().cpu().numpy()
    write(A.run_root / "PRESTEP_CONTACT_MATRIX.json", {
        "shape": list(matrix0.shape), "max_abs": float(np.abs(matrix0).max()),
        "left_row": matrix0[env.left_contact_id].tolist(),
        "right_row": matrix0[env.right_contact_id].tolist(),
        "left_contact_id": int(env.left_contact_id), "right_contact_id": int(env.right_contact_id),
        "body_names": list(mod.BOX_CONTACT_NAMES),
    })

    # Place the dynamic box at a measured ~0.30 m sphere-front gap.  The box
    # is kept in the same world frame; no collision or asset parameter is
    # changed by this probe.
    sphere = env._sphere_centers()[0].detach()
    box_x = float(sphere[:, 0].mean() + mod.SPHERE_OFFSETS[0][0] * 0.0 + 0.032 + 0.30 + mod.BOX_DIMS[0] / 2.0)
    env.box_center_x = box_x
    env.reset(seed=A.seed)
    # reset uses box_center_x; after reset read the actual measured gap.
    sphere = env._sphere_centers()[0].detach()
    box = env.box.data.root_pos_w[0].detach()
    initial_gap = (box[0] - mod.BOX_DIMS[0] / 2.0 - sphere[:, 0] - 0.032).cpu().numpy()
    rows = []
    steps = int(round(A.seconds / mod.CONTROL_DT))
    action = torch.zeros((1, mod.ACTION_DIM), device=env.device)
    action[0, 0] = 0.30
    initial_box_x = float(env.box.data.root_pos_w[0, 0])
    first_force = None
    first_disp = None
    with torch.no_grad():
        for k in range(steps):
            obs, reward, term, trunc, _ = env.step(action)
            sph = env._sphere_centers()[0].detach().cpu().numpy()
            bp = env.box.data.root_pos_w[0].detach().cpu().numpy()
            bv = env.box.data.root_lin_vel_w[0].detach().cpu().numpy()
            mat = env._box_contact_matrix()[0].detach().cpu().numpy()
            lv = mat[env.left_contact_id]; rv = mat[env.right_contact_id]
            ln = float(np.linalg.norm(lv)); rn = float(np.linalg.norm(rv))
            gap = bp[0] - mod.BOX_DIMS[0] / 2.0 - sph[:, 0] - 0.032
            if first_force is None and max(ln, rn) > mod.CONTACT_THRESHOLD_N:
                first_force = (k + 1) * mod.CONTROL_DT
            if first_disp is None and abs(bp[0] - initial_box_x) > 1e-5:
                first_disp = (k + 1) * mod.CONTROL_DT
            rows.append({"step": k, "time_s": (k + 1) * mod.CONTROL_DT,
                         "gap_left_m": float(gap[0]), "gap_right_m": float(gap[1]),
                         "left_force_x": float(lv[0]), "left_force_y": float(lv[1]), "left_force_z": float(lv[2]), "left_force_n": ln,
                         "right_force_x": float(rv[0]), "right_force_y": float(rv[1]), "right_force_z": float(rv[2]), "right_force_n": rn,
                         "left_contact": int(ln > mod.CONTACT_THRESHOLD_N), "right_contact": int(rn > mod.CONTACT_THRESHOLD_N),
                         "box_x": float(bp[0]), "box_vx": float(bv[0]), "box_displacement": float(bp[0] - initial_box_x),
                         "root_vx": float(env.robot.data.root_lin_vel_b[0, 0]),
                         "done": bool((term | trunc)[0])})
            if bool((term | trunc)[0]):
                break
    with (A.run_root / "CONTACT_PROBE.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    summary = {
        "box_center_x": box_x, "initial_geometric_gap_m": initial_gap.tolist(),
        "first_filtered_force_s": first_force, "first_box_displacement_s": first_disp,
        "max_left_force_N": max((r["left_force_n"] for r in rows), default=0.0),
        "max_right_force_N": max((r["right_force_n"] for r in rows), default=0.0),
        "box_displacement_m": rows[-1]["box_displacement"] if rows else 0.0,
        "box_vx_max": max((abs(r["box_vx"]) for r in rows), default=0.0),
        "bilateral_fraction": float(np.mean([r["left_contact"] and r["right_contact"] for r in rows])) if rows else 0.0,
        "duration_s": len(rows) * mod.CONTROL_DT,
        "contact_source": "box ContactSensor.force_matrix_w filtered to left_rubber_hand/right_rubber_hand rows",
        "no_training": True,
    }
    write(A.run_root / "CONTACT_PROBE_SUMMARY.json", summary)
    env.close(); mod.simulation_app.close()
    print(json.dumps(clean({"stage": tree, "summary": summary}), indent=2), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        write(A.run_root / "FAILURE.json", {"type": type(exc).__name__, "error": str(exc)})
        raise
