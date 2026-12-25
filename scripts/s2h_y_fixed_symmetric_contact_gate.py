#!/usr/bin/env python3
import sys, importlib, json, math, csv
from pathlib import Path
import numpy as np
REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push"); RUNS=REPO.parent/"runs"; FALCON=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON"); S2HP=REPO/"scripts/s2hp_first_physx_step_bisection.py"; ROOT=RUNS/"s2h_y_fixed_symmetric_contact_gate_20260823_000000"; ROOT.mkdir(parents=True,exist_ok=True); ERG_TARGETS=RUNS/"s2b_autonomous_push_workspace_to_straight_push_20260821/phase0/ERGONOMIC_PUSH_TARGETS.json"; DT=.02; PDT=.005
UPPER_NAMES=("left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint","left_elbow_joint","left_wrist_roll_joint","left_wrist_pitch_joint","left_wrist_yaw_joint","right_shoulder_pitch_joint","right_shoulder_roll_joint","right_shoulder_yaw_joint","right_elbow_joint","right_wrist_roll_joint","right_wrist_pitch_joint","right_wrist_yaw_joint")
NON_HAND_NAMES=("pelvis","left_hip_pitch_link","right_hip_pitch_link","waist_yaw_link","left_hip_roll_link","right_hip_roll_link","waist_roll_link","left_hip_yaw_link","right_hip_yaw_link","torso_link","left_knee_link","right_knee_link","left_ankle_pitch_link","right_ankle_pitch_link","left_ankle_roll_link","right_ankle_roll_link","left_shoulder_pitch_link","right_shoulder_pitch_link","left_shoulder_roll_link","right_shoulder_roll_link","left_shoulder_yaw_link","right_shoulder_yaw_link","left_elbow_link","right_elbow_link","left_wrist_roll_link","right_wrist_roll_link","left_wrist_pitch_link","right_wrist_pitch_link","left_wrist_yaw_link","right_wrist_yaw_link")
CANON_R=np.asarray(((1.,0.,0.),(0.,-1.,0.),(0.,0.,-1.)))
def dump(p,x): p=Path(p); p.parent.mkdir(parents=True,exist_ok=True); p.write_text(json.dumps(x,indent=2,sort_keys=True,default=lambda o:o.tolist() if hasattr(o,"tolist") else str(o))+"\n")
def clean(x):
 import torch
 if isinstance(x,torch.Tensor): return clean(x.detach().cpu().tolist())
 if isinstance(x,np.ndarray): return x.tolist()
 if isinstance(x,dict): return {k:clean(v) for k,v in x.items()}
 if isinstance(x,(list,tuple)): return [clean(v) for v in x]
 return x

def importmods():
 sys.path[:0]=[str(REPO/"src"),str(REPO/"scripts"),str(FALCON)]
 old=list(sys.argv); sys.argv=[str(S2HP),"--gate","P2","--run-root",str(ROOT/"_s2hp_import"),"--seed","42","--num-envs","1"]
 try:
  hp=importlib.import_module("s2hp_first_physx_step_bisection"); d=hp.import_s2d_task(); return hp,d
 finally: sys.argv=old

def build(hp,d):
 import torch
 s1=d.legacy.base.s1; lim=hp.load_s2hr_limits(); C=hp.make_contract_env_class(d)
 class E(C):
  def _setup_scene(self):
   self.robot=s1.Articulation(self.cfg.robot); self.box=s1.RigidObject(self.cfg.box); self.box_robot_contact=s1.ContactSensor(self.cfg.box_robot_contact); self.all_contacts=s1.ContactSensor(self.cfg.all_robot_contact)
   c=s1.ContactSensorCfg
   self.left_palmar_sensor=s1.ContactSensor(c(prim_path="/World/envs/env_.*/Robot/left_rubber_hand",filter_prim_paths_expr=["/World/envs/env_.*/Box"],max_contact_data_count_per_prim=32,history_length=0,update_period=PDT))
   self.right_palmar_sensor=s1.ContactSensor(c(prim_path="/World/envs/env_.*/Robot/right_rubber_hand",filter_prim_paths_expr=["/World/envs/env_.*/Box"],max_contact_data_count_per_prim=32,history_length=0,update_period=PDT))
   self.nonhand_box_sensor=s1.ContactSensor(c(prim_path="/World/envs/env_.*/Box",filter_prim_paths_expr=[f"/World/envs/env_.*/Robot/{n}" for n in NON_HAND_NAMES],max_contact_data_count_per_prim=32,history_length=0,update_period=PDT))
   self.scene.articulations["robot"]=self.robot; self.scene.rigid_objects["box"]=self.box
   for k,v in (("box_robot_contact",self.box_robot_contact),("all_contacts",self.all_contacts),("left_palmar_box",self.left_palmar_sensor),("right_palmar_box",self.right_palmar_sensor),("nonhand_box",self.nonhand_box_sensor)): self.scene.sensors[k]=v
   self._spawn_fixed_task_pads(); self.cfg.terrain.num_envs=self.scene.cfg.num_envs; self.cfg.terrain.env_spacing=self.scene.cfg.env_spacing; self.terrain=self.cfg.terrain.class_type(self.cfg.terrain); self.scene.clone_environments(copy_from_source=False); s1.sim_utils.DomeLightCfg(intensity=2000.,color=(.75,.75,.75)).func("/World/Light",s1.sim_utils.DomeLightCfg(intensity=2000.,color=(.75,.75,.75)))
 cfg=d.legacy.S1ZJEnvCfg(); cfg.scene.num_envs=1; cfg.seed=42; cfg.episode_length_s=10.; cfg.observation_space=d.S2D_OBS_DIM; cfg.s1p_seed_record=d.legacy.SEED
 return E(cfg,"P3_FINAL_QTARGET_LIMITER",lim),d

def load_lower(dev):
 import torch
 from falcon_g1.s1_push_training import recovered_actor_branch,OFFICIAL_ONNX_SHA256
 p=RUNS/"stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/lower_actor_recovered.pt"; payload=torch.load(p,map_location="cpu",weights_only=False)
 if payload.get("official_onnx_sha256")!=OFFICIAL_ONNX_SHA256: raise RuntimeError("OFFICIAL_LOWER_PROVENANCE_MISMATCH")
 return recovered_actor_branch(payload).to(dev).eval(),str(p)

def qrot(q,v):
 import torch
 qv=q[1:]; uv=torch.cross(qv,v,dim=-1); uuv=torch.cross(qv,uv,dim=-1); return v+2*(q[0]*uv+uuv)
def qmat(q):
 w,x,y,z=q; return np.asarray([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]],dtype=float)
def poses(e,frame):
 out=[]
 for i,side in enumerate(("left","right")):
  bi=e.robot.body_names.index(side+"_rubber_hand"); hp=e.robot.data.body_pos_w[0,bi]; hq=e.robot.data.body_quat_w[0,bi]; p=(hp+qrot(hq,e.pad_front_local[i])).detach().cpu().numpy(); R=qmat(hq.detach().cpu().numpy())@np.asarray(frame[side]["rotation"]); out.append((p,R))
 return out
def snap(e):
 import torch
 out={}
 for k,s,b in (("left",e.left_palmar_sensor,"left_rubber_hand"),("right",e.right_palmar_sensor,"right_rubber_hand")):
  n=s.data.net_forces_w; v=n.reshape(1,-1,3).sum(1)[0] if n is not None else torch.zeros(3,device=e.device); m=s.data.force_matrix_w; out[k]={"actual_sensor_body":b,"filtered_box_body":"/World/envs/env_0/Box","net_forces_w":v.detach().cpu().tolist(),"force_matrix_w":None if m is None else m.detach().cpu().tolist(),"force_norm_N":float(torch.linalg.vector_norm(v).cpu()),"normal_projection_N":float(-v[0].cpu())}
 m=e.nonhand_box_sensor.data.force_matrix_w
 if m is None: out["nonhand"]={"actual_sensor_body":"/World/envs/env_0/Box","filtered_box_body":["/World/envs/env_0/Robot/"+n for n in NON_HAND_NAMES],"force_matrix_w":None,"max_force_N":0.}
 else:
  if m.ndim==4 and m.shape[1]==1:m=m[:,0]
  a=m[0].detach().cpu().numpy(); out["nonhand"]={"actual_sensor_body":"/World/envs/env_0/Box","filtered_box_body":["/World/envs/env_0/Robot/"+n for n in NON_HAND_NAMES],"force_matrix_w":a.tolist(),"max_force_N":float(np.linalg.norm(a,axis=-1).max())}
 return out

def place_box(e, center):
 import torch
 pose=torch.zeros((1,7),device=e.device,dtype=torch.float32)
 pose[:, :3]=torch.as_tensor(center,device=e.device,dtype=pose.dtype)
 pose[:, 3]=1.0
 vel=torch.zeros((1,6),device=e.device,dtype=torch.float32)
 e.box.write_root_pose_to_sim(pose); e.box.write_root_velocity_to_sim(vel); e.box.write_data_to_sim()

def qref_from(e,qpre,dl,dr):
 import torch
 pd=torch.zeros(1,12,device=e.device,dtype=qpre.dtype); pd[0,0]=dl; pd[0,6]=dr; dq=torch.matmul(pd,e._dynamic_full_pose_pinv.T)[0]; return torch.maximum(torch.minimum(qpre+dq,e.q_upper[15:]),e.q_lower[15:])
def run():
 import torch
 hp,d=importmods(); e,d=build(hp,d); lower,lower_path=load_lower(e.device); fam=json.loads((RUNS/"s2b_autonomous_push_workspace_to_straight_push_20260821/phase0/ERGONOMIC_PUSH_TARGETS.json").read_text()); cand=next(x for x in fam["candidates"] if x["candidate_id"]=="ERG_A"); qseed=np.asarray(cand["q_upper_14"],dtype=np.float32); frame=__import__("falcon_g1.physical_palmar_frame",fromlist=["physical_palmar_frame_payload"]).physical_palmar_frame_payload()[1]
 e.reset(seed=42); e.set_no_box_mode(True); q=e.default.clone(); q[15:]=torch.tensor(qseed,device=e.device); qi=q[e.to_isaac].unsqueeze(0); e.robot.write_joint_state_to_sim(qi,torch.zeros_like(qi)); e.robot.set_joint_position_target(qi); e.robot.write_data_to_sim(); e.scene.write_data_to_sim(); e.seed_upper=q[15:].clone(); e.dynamic_upper_reference[:]=q[15:]; e.set_upper_reference(e.dynamic_upper_reference); e.s2hp_q_prev.copy_(q[15:]); e.s2hp_v_prev.zero_(); obs=e._s2d_observations(True)["lower"][:,:575].detach().clone(); stand=[]
 with torch.no_grad():
  for k in range(50):
   a=torch.cat((lower(obs),torch.zeros(1,14,device=e.device)),dim=-1); e.dynamic_upper_reference[:]=e.seed_upper; e.step(a); obs=e.latest_s2d_obs["lower"][:,:575].detach().clone()
   if k>=25:
    ps=poses(e,frame); stand.append({"time_s":(k+1)*DT,"left_position_w":ps[0][0].tolist(),"right_position_w":ps[1][0].tolist(),"left_rotation_w":ps[0][1].tolist(),"right_rotation_w":ps[1][1].tolist(),"q_upper_14":e.robot.data.joint_pos[:,e.to_official][0,15:].detach().cpu().tolist(),"root_position_w":e.robot.data.root_pos_w[0].detach().cpu().tolist()})
 lm=np.mean([r["left_position_w"] for r in stand],axis=0); rm=np.mean([r["right_position_w"] for r in stand],axis=0); qpre=torch.tensor(np.mean([r["q_upper_14"] for r in stand],axis=0),device=e.device,dtype=e.seed_upper.dtype); half=abs(float((lm[1]-rm[1])/2)); z=float((lm[2]+rm[2])/2-.4); center=np.asarray(((lm[0]+rm[0])/2+.72,(lm[1]+rm[1])/2,.4)); templ={"schema":"S2H_Y_FIXED_SYMMETRIC_CONTACT_TEMPLATE_V1","selected_candidate":"ERG_A","source":str(ERG_TARGETS),"stand_window_s":[.5,1.0],"stand_samples":len(stand),"box_dimensions_m":[1.4,.7,.8],"box_mass_kg":5.,"box_friction":.15,"box_center_w":center.tolist(),"contact_height_m":float((lm[2]+rm[2])/2),"half_separation_m":half,"canonical_palmar_face_rotation":CANON_R.tolist(),"left_contact_pose_box":[-.70,half,z],"right_contact_pose_box":[-.70,-half,z],"left_precontact_pose_box":[-.72,half,z],"right_precontact_pose_box":[-.72,-half,z],"stand_rows":stand,"status":"FIXED_UNIQUE_TEMPLATE"}
 # Align the measured mean q with the live root and zero qdot before placing the box.
 qfull=e.seed_q.clone(); qfull[15:]=qpre; qi=qfull[e.to_isaac].unsqueeze(0); e.robot.write_joint_state_to_sim(qi,torch.zeros_like(qi)); e.robot.set_joint_position_target(qi); e.robot.write_root_velocity_to_sim(torch.zeros((1,6),device=e.device,dtype=torch.float32)); e.robot.write_data_to_sim()
 aligned=poses(e,frame); pL,pR=aligned[0][0],aligned[1][0]; dxy=pL[:2]-pR[:2]; yaw=float(np.arctan2(-dxy[0],dxy[1])); cy,sy=float(np.cos(yaw)),float(np.sin(yaw)); Rz=np.asarray(((cy,-sy,0.),(sy,cy,0.),(0.,0.,1.)),dtype=np.float32); mid=(pL+pR)/2.; center=np.asarray(mid+Rz@np.asarray((.72,0.,-z),dtype=np.float32),dtype=np.float32); templ["box_center_w"]=center.tolist(); templ["box_yaw_rad"]=yaw; templ["box_quaternion_wxyz"]=[float(np.cos(yaw/2)),0.,0.,float(np.sin(yaw/2))]; dump(ROOT/"FIXED_CONTACT_TEMPLATE.json",templ)
 for n,k in (("LEFT_CONTACT_POSE_BOX.json","left_contact_pose_box"),("RIGHT_CONTACT_POSE_BOX.json","right_contact_pose_box"),("LEFT_PRECONTACT_POSE_BOX.json","left_precontact_pose_box"),("RIGHT_PRECONTACT_POSE_BOX.json","right_precontact_pose_box")): dump(ROOT/n,templ[k])
 e.set_no_box_mode(False); pose=torch.tensor([[*center,float(np.cos(yaw/2)),0.,0.,float(np.sin(yaw/2))]],device=e.device,dtype=torch.float32); e.box.write_root_pose_to_sim(pose); e.box.write_root_velocity_to_sim(torch.zeros((1,6),device=e.device,dtype=torch.float32)); e.box.write_data_to_sim(); e.dynamic_upper_reference[:]=qpre; e.set_upper_reference(e.dynamic_upper_reference); e.s2hp_q_prev.copy_(qpre); e.s2hp_v_prev.zero_()
 for s in (e.left_palmar_sensor,e.right_palmar_sensor,e.nonhand_box_sensor): s.reset()
 e.scene.write_data_to_sim(); e.sim.step(render=False); e.scene.update(PDT); c0=snap(e); s0=e._surface_state(); e.reference_box_pos=e.box.data.root_pos_w.detach().clone(); e.reference_box_quat=e.box.data.root_quat_w.detach().clone(); e.dynamic_upper_reference[:]=qpre
 def fixed_dynamic_reference():
  e.set_upper_reference(e.dynamic_upper_reference); return torch.zeros((1,12),device=e.device,dtype=e.seed_upper.dtype)
 e._dynamic_reference_from_box=fixed_dynamic_reference
 c0_left_legal=bool(c0["left"]["force_norm_N"]>.25 and float(s0[2][0,0].cpu())<=20. and bool(s0[3][0,0]) and abs(float(s0[0][0,0].cpu()))<=.035); c0_right_legal=bool(c0["right"]["force_norm_N"]>.25 and float(s0[2][0,1].cpu())<=20. and bool(s0[3][0,1]) and abs(float(s0[1][0,0].cpu()))<=.035); contract={"status":"PASS" if c0["left"]["force_norm_N"]<.1 and c0["right"]["force_norm_N"]<.1 and not c0_left_legal and not c0_right_legal else "CONTACT_SENSOR_CONTRACT_FAIL","zero_action_physics_step":True,"left":c0["left"],"right":c0["right"],"nonhand":c0["nonhand"],"legal_contact_left":c0_left_legal,"legal_contact_right":c0_right_legal,"surface_state_after_zero_step":{"left_gap_m":float(s0[0][0,0].cpu()),"right_gap_m":float(s0[1][0,0].cpu()),"left_angle_deg":float(s0[2][0,0].cpu()),"right_angle_deg":float(s0[2][0,1].cpu()),"left_in_face":bool(s0[3][0,0]),"right_in_face":bool(s0[3][0,1])}}; dump(ROOT/"CONTACT_SENSOR_CONTRACT.json",contract)
 if contract["status"]!="PASS": dump(ROOT/"S2H_Y_RESULT.json",{"status":"FAIL","failure_class":"CONTACT_SENSOR_CONTRACT_FAIL","template":templ,"contract":contract}); return 1
 rows=[]; first={"left":None,"right":None}; latch={"left":None,"right":None}; bil_start=None; fall=False; illegal=False
 with torch.no_grad():
  for k in range(200):
   t=k*DT; dl=.01*t if latch["left"] is None else latch["left"]; dr=.01*t if latch["right"] is None else latch["right"]; qr=qref_from(e,qpre,dl,dr); e.dynamic_upper_reference[:]=qr; e.set_upper_reference(e.dynamic_upper_reference); obs=e.latest_s2d_obs["lower"][:,:575].detach().clone(); e.step(torch.cat((lower(obs),torch.zeros(1,14,device=e.device)),dim=-1)); s=snap(e); fl=s["left"]["normal_projection_N"]>.25 and s["left"]["force_norm_N"]>.25; fr=s["right"]["normal_projection_N"]>.25 and s["right"]["force_norm_N"]>.25
   surf=e._surface_state(); fl=fl and bool(float(surf[2][0,0].cpu())<=20. and bool(surf[3][0,0]) and abs(float(surf[0][0,0].cpu()))<=.035); fr=fr and bool(float(surf[2][0,1].cpu())<=20. and bool(surf[3][0,1]) and abs(float(surf[1][0,0].cpu()))<=.035)
   if fl and first["left"] is None:first["left"]=t+DT;latch["left"]=dl
   if fr and first["right"] is None:first["right"]=t+DT;latch["right"]=dr
   both=fl and fr
   if both and bil_start is None:bil_start=t+DT
   non=s["nonhand"]["max_force_N"]; root=e.robot.data.root_pos_w[0]; illegal|=non>5.; fall|=float(root[2].cpu())<.55
   rows.append({"time_s":t+DT,"desired_gap_left_m":.02-dl,"desired_gap_right_m":.02-dr,"left_legal":int(fl),"right_legal":int(fr),"bilateral_legal":int(both),"first_left_s":first["left"],"first_right_s":first["right"],"left_gap_m":float(e._surface_state()[0][0,0].cpu()),"right_gap_m":float(e._surface_state()[1][0,0].cpu()),"left_sensor":s["left"],"right_sensor":s["right"],"nonhand_sensor":s["nonhand"],"box_position_w":e.box.data.root_pos_w[0].cpu().tolist(),"box_vx_mps":float(e.box.data.root_lin_vel_w[0,0].cpu()),"box_vy_mps":float(e.box.data.root_lin_vel_w[0,1].cpu()),"box_wz_rps":float(e.box.data.root_ang_vel_w[0,2].cpu()),"fall":bool(fall),"illegal_contact":bool(illegal)})
   if bil_start is not None and t+DT-bil_start>=.5: break
 bil_dur=sum(DT for r in rows if r["bilateral_legal"]); status="PASS" if bil_dur>=.5 and not fall and not illegal else "FAIL"; max_single=max((max(r["left_sensor"]["force_norm_N"],r["right_sensor"]["force_norm_N"]) for r in rows),default=0.); failure=None if status=="PASS" else ("PALM_COLLIDER_GEOMETRY_FAIL" if illegal else ("FIRST_HAND_OVERLOAD" if max_single>30. else ("SECOND_HAND_NEVER_REACHES" if (first["left"] is not None) != (first["right"] is not None) else "PRECONTACT_TRACKING_FAIL"))); dump(ROOT/"contact_metrics_rows.json",rows)
 with (ROOT/"metrics_50Hz.csv").open("w",newline="") as f:
  cols=["time_s","desired_gap_left_m","desired_gap_right_m","left_gap_m","right_gap_m","left_legal","right_legal","bilateral_legal","first_left_s","first_right_s","box_vx_mps","box_vy_mps","box_wz_rps","fall","illegal_contact"]; w=csv.DictWriter(f,fieldnames=cols); w.writeheader(); w.writerows([{k:r[k] for k in cols} for r in rows])
 result={"schema":"S2H_Y_FIXED_SYMMETRIC_CONTACT_GATE_V1","status":status,"failure_class":failure,"template":templ,"contract":contract,"first_left_contact_s":first["left"],"first_right_contact_s":first["right"],"first_to_second_delay_s":None if first["left"] is None or first["right"] is None else abs(first["left"]-first["right"]),"bilateral_duration_s":bil_dur,"bilateral_fraction":float(np.mean([r["bilateral_legal"] for r in rows])) if rows else 0.,"fall":fall,"illegal_contact":illegal,"metrics_csv":str(ROOT/"metrics_50Hz.csv"),"official_lower":lower_path,"no_training":True,"no_force_servo":True}; dump(ROOT/"S2H_Y_RESULT.json",result); print(json.dumps(result,indent=2)); return 0 if status=="PASS" else 1
if __name__=="__main__":
 try: raise SystemExit(run())
 finally:
  try:
   import omni.kit.app; omni.kit.app.get_app().shutdown()
  except Exception: pass
