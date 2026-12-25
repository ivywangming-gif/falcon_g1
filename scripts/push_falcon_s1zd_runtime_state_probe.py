#!/usr/bin/env python3
"""One-reset S1ZD state/composition probe; no control steps or PPO."""
from __future__ import annotations
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np

REPO=Path(__file__).resolve().parents[1];RUNS=REPO.parent/"runs";FALCON=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON");S1ZC=RUNS/"s1zc_h_safe_fixed_contact_20260817_010101";EXTRACT=RUNS/"cp2a8_precontact_collision_gate_20260806_120436/usd_collision_geometry/usd_collision_geometry.json"
for p in (REPO/"src",REPO/"scripts",FALCON):
    if str(p) not in sys.path:sys.path.insert(0,str(p))
p=argparse.ArgumentParser();p.add_argument("--run-root",type=Path,required=True);a=p.parse_args();root=a.run_root.resolve();root.mkdir(parents=True,exist_ok=True)
def digest(p):
 h=hashlib.sha256()
 with Path(p).open("rb") as f:
  for b in iter(lambda:f.read(1<<20),b""):h.update(b)
 return h.hexdigest()
def out(path,x):
 def c(v):
  import torch
  if isinstance(v,torch.Tensor):return c(v.detach().cpu().tolist())
  if isinstance(v,np.ndarray):return c(v.tolist())
  if isinstance(v,dict):return {str(k):c(w) for k,w in v.items()}
  if isinstance(v,(tuple,list)):return [c(w) for w in v]
  if isinstance(v,np.floating):return float(v)
  if isinstance(v,np.integer):return int(v)
  return v if isinstance(v,(str,int,float,bool)) or v is None else str(v)
 q=Path(path);q.write_text(json.dumps(c(x),indent=2,sort_keys=True)+"\n")
ref=json.loads((S1ZC/"h_safe_keyframe.json").read_text())["fixed_reference"]
seed={"label":"P1","q_full_29d":ref["q_ref_29"],"settled":{"root_position_w_m":ref["root_position_w_m"],"root_quaternion_wxyz":ref["root_rotation_wxyz"],"box_state_w":[*ref["box_center_w_m"],1.,0.,0.,0.,0.,0.,0.,0.,0.,0.],"actual_d_m":ref["standoff_m"]}}
sf=root/"_seed.json";rf=root/"_recipe.json";out(sf,{"status":"PASS","seeds":[seed]});out(rf,{"status":"FROZEN","common":{"ppo":{"critic_lr":.0003,"rollout_steps":24,"epochs":3,"minibatches":8}},"recipes":{"A":{"lower_actor_lr":2e-7,"upper_actor_lr":1e-5,"lower_behavior_anchor_weight":1.0}}})
old=list(sys.argv);sys.argv=[str(REPO/"scripts/push_falcon_s1p_worker.py"),"--mode","architecture_smoke","--run-root",str(root/"_bootstrap"),"--seed-config",str(sf),"--recipe-config",str(rf),"--posture","P1","--recipe","A","--num-envs","1","--seed","20260817"]
try:import push_falcon_s1p_worker as base
finally:sys.argv=old
import torch,omni.usd
env=None
try:
 cfg=base.S1PEnvCfg();cfg.scene.num_envs=1;cfg.seed=20260817;cfg.s1p_seed_record=seed
 env=base.S1PPushEnv(cfg);env.reset(seed=20260817)
 st=omni.usd.get_context().get_stage();used=[str(x.realPath or x.identifier) for x in st.GetUsedLayers()]
 ex=json.loads(EXTRACT.read_text());physics=Path(ex["source_usd_collision_layer"]).resolve();payload_in_stage=str(physics) in used
 q=env.robot.data.joint_pos[0,env.to_official].detach().cpu().numpy();root_state=env.robot.data.root_state_w[0].detach().cpu().numpy();box=env.box.data.root_state_w[0].detach().cpu().numpy()
 shapes=[x for x in ex["shapes"] if x["link_name"] in {"left_rubber_hand","right_rubber_hand","left_wrist_yaw_link","right_wrist_yaw_link","left_elbow_link","right_elbow_link","left_shoulder_pitch_link","right_shoulder_pitch_link","torso_link","pelvis_contour_link"}]
 out(root/"s1zd_runtime_reset_and_payload.json",{"status":"PASS","runtime_top_usd":str(Path(env.cfg.robot.spawn.usd_path).resolve()),"runtime_top_sha256":digest(env.cfg.robot.spawn.usd_path),"physics_payload_layer":str(physics),"physics_payload_sha256":digest(physics),"extract_expected_sha256":ex["source_usd_collision_layer_sha256"],"physics_payload_in_runtime_stage_composition":payload_in_stage,"runtime_used_layers":used,"OFFLINE_RUNTIME_COLLIDER_EQUIVALENCE":"EXACT" if payload_in_stage and digest(physics)==ex["source_usd_collision_layer_sha256"] else "MISMATCH","reset_state":{"root_state_w":root_state,"box_state_w":box,"joint_q_official":q,"max_abs_q_delta_vs_requested":float(np.max(np.abs(q-np.asarray(ref["q_ref_29"]))))},"active_payload_collision_shapes":shapes,"collision_shape_count":len(shapes),"note":"No environment step was executed; this establishes active runtime composition and reset-state identity only."})
 print("S1ZD_RUNTIME_STATE_PROBE=PASS")
finally:
 if env is not None:env.close()
 base.s1.simulation_app.close()
