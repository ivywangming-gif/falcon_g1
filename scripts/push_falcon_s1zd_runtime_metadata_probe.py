#!/usr/bin/env python3
"""Read active Isaac runtime collision metadata for S1ZD; no step/no PPO."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
S1ZC = RUNS / "s1zc_h_safe_fixed_contact_20260817_010101"
for entry in (REPO / "src", REPO / "scripts", FALCON):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))


parser = argparse.ArgumentParser()
parser.add_argument("--run-root", required=True, type=Path)
args = parser.parse_args()
root = args.run_root.resolve()
root.mkdir(parents=True, exist_ok=False)


def clean(value):
    import torch
    if isinstance(value, torch.Tensor): return clean(value.detach().cpu().tolist())
    if isinstance(value, np.ndarray): return clean(value.tolist())
    if isinstance(value, dict): return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)): return [clean(v) for v in value]
    if isinstance(value, np.integer): return int(value)
    if isinstance(value, np.floating): return float(value)
    return value if isinstance(value, (str, int, float, bool)) or value is None else str(value)


def save(path: Path, value: dict) -> None:
    path.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")


reference = json.loads((S1ZC / "h_safe_keyframe.json").read_text())["fixed_reference"]
seed = {"label": "P1", "q_full_29d": reference["q_ref_29"], "settled": {"root_position_w_m": reference["root_position_w_m"], "root_quaternion_wxyz": reference["root_rotation_wxyz"], "box_state_w": [*reference["box_center_w_m"], 1., 0., 0., 0., 0., 0., 0., 0., 0., 0.], "actual_d_m": reference["standoff_m"]}}
seed_path = root / "_seed.json"
recipe_path = root / "_recipe.json"
save(seed_path, {"status": "PASS", "seeds": [seed]})
save(recipe_path, {"status": "FROZEN", "common": {"ppo": {"critic_lr": .0003, "rollout_steps": 24, "epochs": 3, "minibatches": 8}}, "recipes": {"A": {"lower_actor_lr": 2e-7, "upper_actor_lr": 1e-5, "lower_behavior_anchor_weight": 1.0}}})
old_argv = list(sys.argv)
sys.argv = [str(REPO / "scripts/push_falcon_s1p_worker.py"), "--mode", "architecture_smoke", "--run-root", str(root / "_bootstrap"), "--seed-config", str(seed_path), "--recipe-config", str(recipe_path), "--posture", "P1", "--recipe", "A", "--num-envs", "1", "--seed", "20260817"]
try:
    import push_falcon_s1p_worker as base
finally:
    sys.argv = old_argv


env = None
try:
    from pxr import PhysxSchema, UsdGeom, UsdPhysics
    import omni.usd
    cfg = base.S1PEnvCfg()
    cfg.scene.num_envs = 1
    cfg.seed = 20260817
    cfg.s1p_seed_record = seed
    env = base.S1PPushEnv(cfg)
    env.reset(seed=20260817)
    stage = omni.usd.get_context().get_stage()
    wanted = ("pelvis_contour_link", "torso_link", "left_shoulder_pitch_link", "right_shoulder_pitch_link", "left_elbow_link", "right_elbow_link", "left_wrist_yaw_link", "right_wrist_yaw_link", "left_rubber_hand", "right_rubber_hand", "left_wrist_pitch_link", "right_wrist_pitch_link", "left_wrist_roll_link", "right_wrist_roll_link")
    rows = []
    filtered = []
    for prim in stage.Traverse():
        path = str(prim.GetPath())
        link = next((x for x in wanted if f"/{x}/" in path), None)
        if link is None:
            continue
        collision = prim.HasAPI(UsdPhysics.CollisionAPI) or prim.HasAPI(PhysxSchema.PhysxCollisionAPI)
        if not collision:
            continue
        pc = PhysxSchema.PhysxCollisionAPI(prim)
        attrs = {}
        for attr in prim.GetAttributes():
            name = attr.GetName()
            if any(token in name.lower() for token in ("collision", "contact", "rest", "offset", "approximation", "group")):
                attrs[name] = clean(attr.Get())
        rows.append({"link": link, "prim_path": path, "shape_type": prim.GetTypeName(), "applied_schemas": list(prim.GetAppliedSchemas()), "collision_enabled": clean(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()), "contact_offset_m": clean(pc.GetContactOffsetAttr().Get()), "rest_offset_m": clean(pc.GetRestOffsetAttr().Get()), "torsional_patch_radius_m": clean(pc.GetTorsionalPatchRadiusAttr().Get()), "min_torsional_patch_radius_m": clean(pc.GetMinTorsionalPatchRadiusAttr().Get()), "local_transform": clean(UsdGeom.Xformable(prim).GetLocalTransformation()[0]), "authored_collision_metadata": attrs})
        api = UsdPhysics.FilteredPairsAPI(prim)
        if prim.HasAPI(UsdPhysics.FilteredPairsAPI):
            targets = api.GetFilteredPairsRel().GetTargets()
            filtered.append({"prim_path": path, "targets": [str(x) for x in targets]})
    save(root / "s1zd_runtime_collision_metadata.json", {"status": "PASS", "steps_executed": 0, "runtime_stage": "Isaac Lab + Isaac Sim active stage", "robot_self_collision_enabled": True, "relevant_collision_prims": rows, "filtered_pairs": filtered, "note": "None means the attribute is not authored at this prim; Isaac Sim/PhysX uses its resolved default.  No offline visual overlap is promoted to an active collision by this probe."})
    print("S1ZD_RUNTIME_METADATA_PROBE=PASS")
finally:
    if env is not None:
        env.close()
    base.s1.simulation_app.close()
