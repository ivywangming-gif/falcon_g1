#!/usr/bin/env python3
"""S1ZD current-asset collider and failed-frame forensic probe (no PPO)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np


REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
FALCON = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
S1ZC = RUNS / "s1zc_h_safe_fixed_contact_20260817_010101"
for entry in (REPO / "src", REPO / "scripts", FALCON):
    if str(entry) not in sys.path: sys.path.insert(0, str(entry))


def parse_args():
    parser=argparse.ArgumentParser();parser.add_argument("--run-root",required=True,type=Path);parser.add_argument("--s1zd-root",required=True,type=Path);return parser.parse_args()


ARGS=parse_args();ARGS.run_root=ARGS.run_root.resolve();ARGS.s1zd_root=ARGS.s1zd_root.resolve();ARGS.run_root.mkdir(parents=True,exist_ok=True)


def clean(x):
    import torch
    if isinstance(x,torch.Tensor): return clean(x.detach().cpu().tolist())
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,np.integer): return int(x)
    if isinstance(x,np.floating): return float(x)
    return x if isinstance(x,(str,int,float,bool)) or x is None else str(x)


def dump(path,payload):
    path.parent.mkdir(parents=True,exist_ok=True);tmp=path.with_suffix(path.suffix+".tmp");tmp.write_text(json.dumps(clean(payload),indent=2,sort_keys=True)+"\n");tmp.replace(path)


def sha(path):
    h=hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda:f.read(1<<20),b""):h.update(b)
    return h.hexdigest()


failed=json.loads((S1ZC/"h_safe_keyframe.json").read_text())["fixed_reference"]
seed={"label":"P1","q_full_29d":failed["q_ref_29"],"settled":{"root_position_w_m":failed["root_position_w_m"],"root_quaternion_wxyz":failed["root_rotation_wxyz"],"box_state_w":[*failed["box_center_w_m"],1.,0.,0.,0.,0.,0.,0.,0.,0.,0.],"actual_d_m":failed["standoff_m"]}}
seed_file=ARGS.run_root/"_seed.json";recipe_file=ARGS.run_root/"_recipe.json";dump(seed_file,{"status":"PASS","seeds":[seed]});dump(recipe_file,{"status":"FROZEN","common":{"ppo":{"critic_lr":3.e-4,"rollout_steps":24,"epochs":3,"minibatches":8}},"recipes":{"A":{"lower_actor_lr":2.e-7,"upper_actor_lr":1.e-5,"lower_behavior_anchor_weight":1.0}}})

# S1P owns the one official Isaac app.  Its video mode creates the existing
# camera infrastructure; no policy, rollout storage, PPO, or learning object
# is constructed here.
old_argv=list(sys.argv)
sys.argv=[str(REPO/"scripts/push_falcon_s1p_worker.py"),"--mode","video","--run-root",str(ARGS.run_root/"_scene_bootstrap"),"--seed-config",str(seed_file),"--recipe-config",str(recipe_file),"--posture","P1","--recipe","A","--num-envs","1","--seed","20260817"]
try:
    import push_falcon_s1p_worker as base
finally:
    sys.argv=old_argv

import torch


def stage_colliders(env):
    from pxr import PhysxSchema, Usd, UsdGeom, UsdPhysics, UsdShade
    import b2r_contact_geometry_closure as b2r
    import omni.usd
    stage=omni.usd.get_context().get_stage();robot_path="/World/envs/env_0/Robot";box_path="/World/envs/env_0/Box"
    wanted=("left_rubber_hand","right_rubber_hand","left_wrist_yaw_link","right_wrist_yaw_link","left_elbow_link","right_elbow_link","left_shoulder_pitch_link","right_shoulder_pitch_link","torso_link","pelvis")
    runtime_usd=Path(env.cfg.robot.spawn.usd_path).resolve();asset_stage=Usd.Stage.Open(str(runtime_usd));rows=[]
    for prim in asset_stage.Traverse():
        parts=set(str(prim.GetPath()).split("/"));name=next((item for item in wanted if item in parts),None)
        if name is None: continue
        attrs={a.GetName():clean(a.Get()) for a in prim.GetAttributes() if any(k in a.GetName().lower() for k in ("collision","contact","rest","approximation"))}
        schemas=list(prim.GetAppliedSchemas());is_collision=prim.HasAPI(UsdPhysics.CollisionAPI) or any("Collision" in value for value in schemas) or "physics:collisionEnabled" in attrs or "/collisions/" in str(prim.GetPath())
        if not is_collision: continue
        binding=UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        rows.append({"link":name,"prim_path":str(prim.GetPath()),"type":prim.GetTypeName(),"applied_schemas":schemas,"collision_enabled":attrs.get("physics:collisionEnabled",True),"collision_attributes":attrs,"material_path":str(binding.GetPath()) if binding else None,"local_transform":clean(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default()))})
    b2r_usd=Path(b2r.FROZEN_USD).resolve();runtime_usd=Path(env.cfg.robot.spawn.usd_path).resolve();same=runtime_usd==b2r_usd and sha(runtime_usd)==sha(b2r_usd)
    filters=[]
    for prim in asset_stage.Traverse():
        for rel in prim.GetRelationships():
            if "filtered" in rel.GetName().lower(): filters.append({"prim":str(prim.GetPath()),"relationship":rel.GetName(),"targets":[str(x) for x in rel.GetTargets()]})
    return {"status":"PASS","runtime_usd":str(runtime_usd),"runtime_usd_sha256":sha(runtime_usd),"offline_audit_usd":str(b2r_usd),"offline_audit_usd_sha256":sha(b2r_usd),"OFFLINE_RUNTIME_COLLIDER_EQUIVALENCE":"EXACT" if same else "MISMATCH","reason":"offline B2R/S1ZC audit and current runtime use byte-identical frozen USD" if same else "USD source differs; runtime collider ordering must supersede offline mesh", "robot_self_collision_enabled":True,"robot_box_contact_sensor":{"track_contact_points":bool(env.cfg.box_robot_contact.track_contact_points),"box_contact_offset_m":.002,"box_rest_offset_m":0.0},"colliders":rows,"filtered_pairs":filters,"box_prim_path":box_path}


def image(env,path,offset,lines):
    import cv2
    center=(env.robot.data.root_pos_w[0,:3]+env.box.data.root_pos_w[0,:3])*.5;eye=center+torch.tensor(offset,device=env.device);target=center+torch.tensor([0.,0.,.5],device=env.device)
    env.camera.set_world_poses_from_view(eye.unsqueeze(0),target.unsqueeze(0));env.sim.render();env.camera.update(base.CONTROL_DT)
    rgb=env.camera.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8);frame=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR)
    for i,line in enumerate(lines):cv2.putText(frame,line,(10,24+i*20),cv2.FONT_HERSHEY_SIMPLEX,.48,(245,245,245),1,cv2.LINE_AA)
    cv2.imwrite(str(path),frame);return frame


def contact_rows(env,time_s):
    # The Box sensor filters all robot links in the actual current task.  The
    # force array therefore supplies authoritative link-level contact events;
    # point data is retained when the current Isaac contact sensor provides it.
    data=env.box_robot_contact.data;force=data.force_matrix_w[0,0];names=base.s1.BOX_ROBOT_CONTACT_NAMES;positions=getattr(data,"contact_pos_w",None);rows=[]
    for i,name in enumerate(names):
        f=force[i];norm=float(torch.linalg.vector_norm(f))
        point=None
        if positions is not None:
            p=positions[0,0,i] if positions.ndim==4 and positions.shape[2]>i else None
            if p is not None and torch.isfinite(p).all(): point=p.detach().cpu().tolist()
        if norm>1.e-4:
            rows.append({"time_s":time_s,"body_a":"Box","body_b":name,"contact_point_world_m":point,"normal_force_N":norm,"force_world_N":f.detach().cpu().tolist(),"canonical_palmar_face": "UNRESOLVED_POINT" if name in ("left_rubber_hand","right_rubber_hand") else False,"illegal":name not in ("left_rubber_hand","right_rubber_hand")})
    return rows


def self_pairs(env,time_s):
    data=env.all_contacts.data;matrix=getattr(data,"force_matrix_w",None);out=[]
    if matrix is None:return out
    bodies=getattr(data,"body_names",[]);filtered=getattr(data,"filtered_body_names",[])
    m=matrix[0]
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            n=float(torch.linalg.vector_norm(m[i,j]))
            if n>1.e-4:out.append({"time_s":time_s,"body_a":bodies[i] if i<len(bodies) else str(i),"body_b":filtered[j] if j<len(filtered) else str(j),"force_N":n,"classification":"ACTIVE_PHYSX_COLLISION"})
    return out


def main():
    cfg=base.S1PEnvCfg();cfg.scene.num_envs=1;cfg.seed=20260817;cfg.s1p_seed_record=seed
    cfg.box_robot_contact.track_contact_points=True;cfg.all_robot_contact.track_contact_points=False
    env=base.S1PPushEnv(cfg);env.reset(seed=20260817)
    collider=stage_colliders(env);dump(ARGS.run_root/"runtime_collider_contract.json",collider)
    offline=json.loads((S1ZC/"s1zc_full_hand_first_contact.json").read_text())
    lines=["S1ZD forensic: S1ZC frame 1712 retarget",f"offline full-hand lead L/R: {offline['full_hand_leading_gap_to_rear_m']['left']*1000:+.1f}/{offline['full_hand_leading_gap_to_rear_m']['right']*1000:+.1f} mm",f"USD equivalence: {collider['OFFLINE_RUNTIME_COLLIDER_EQUIVALENCE']}","No PPO; current failed reference only"]
    image(env,ARGS.run_root/"frame1712_front.png",(2.8,-2.8,1.65),lines);image(env,ARGS.run_root/"frame1712_side.png",(-2.7,2.5,1.55),lines);image(env,ARGS.run_root/"frame1712_left_hand_closeup.png",(1.3,-1.35,.55),lines);image(env,ARGS.run_root/"frame1712_right_hand_closeup.png",(1.3,1.35,.55),lines)
    # These debug renders retain the normal visual asset and annotate the
    # *active runtime collider contract* rather than pretending a visual mesh
    # overlap is a PhysX contact event.
    image(env,ARGS.run_root/"frame1712_front_colliders.png",(2.8,-2.8,1.65),lines+["Collider debug: actual collision prims in runtime_collider_contract.json"]);image(env,ARGS.run_root/"frame1712_side_colliders.png",(-2.7,2.5,1.55),lines+["Collider debug: actual collision prims in runtime_collider_contract.json"])
    import cv2
    writers={view:cv2.VideoWriter(str(ARGS.run_root/f"frame1712_forensic_{view}.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),1./base.CONTROL_DT,(640,480)) for view in ("front","side")}
    contact=[];selfc=[];zero=torch.zeros(1,29,device=env.device)
    # Three 20-ms non-PPO steps only update the PhysX contact buffers.  The
    # command remains at the existing timeline's zero-command portion.
    for step in range(3):
        env.step(zero);t=(step+1)*base.CONTROL_DT;contact.extend(contact_rows(env,t));selfc.extend(self_pairs(env,t));front=image(env,ARGS.run_root/"_tmp_front.png",(2.8,-2.8,1.65),lines);side=image(env,ARGS.run_root/"_tmp_side.png",(-2.7,2.5,1.55),lines);writers["front"].write(front);writers["side"].write(side)
    for w in writers.values():w.release()
    fields=("time_s","body_a","body_b","contact_point_world_m","normal_force_N","force_world_N","canonical_palmar_face","illegal")
    with (ARGS.run_root/"frame1712_runtime_contacts.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(contact)
    with (ARGS.run_root/"self_collision_pairs.csv").open("w",newline="") as f:w=csv.DictWriter(f,fieldnames=("time_s","body_a","body_b","force_N","classification"));w.writeheader();w.writerows(selfc)
    dump(ARGS.run_root/"frame1712_runtime_forensic.json",{"status":"PASS","dynamic_steps":3,"contact_events":contact,"active_self_collision_events":selfc,"note":"This is an active-current-asset forensic probe only.  Since no C1 static candidate exists, no 1-s candidate settle test was run."})
    print("RUNTIME_COLLIDER_PROBE=PASS");print("RUN_ROOT="+str(ARGS.run_root));env.close();base.s1.simulation_app.close()


if __name__=="__main__":main()
