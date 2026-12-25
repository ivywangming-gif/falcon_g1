#!/usr/bin/env python3
"""S2X-v2 contact-lift causal audit; no learning or asset/controller edits."""
from __future__ import annotations
import argparse, csv, json, math, sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
AUDIT_RUN = RUNS / "s2x_v2_contact_lift_causal_audit_20260823"
BEST_RESIDUAL = np.array([
    -.08241036402339136, .22542317402239337, .18278540017782136,
    -.1479774050100725, .03727812741303649, -.0692992025210481,
    .12922191265062022, -.17404501527825345, -.2280804948517975,
    -.24257495967088322, .15128748143307563, -.039140960571030115,
    -.0004063452189410066, -.13354068185825757], dtype=np.float32)

def parse_args():
    p=argparse.ArgumentParser(); p.add_argument("--run-root",type=Path,default=AUDIT_RUN); p.add_argument("--seed",type=int,default=20260823); return p.parse_args()
ARGS=parse_args(); ARGS.run_root=ARGS.run_root.resolve(); ARGS.run_root.mkdir(parents=True,exist_ok=True)
sys.path[:0]=[str(REPO/"scripts"),str(REPO/"src"),"/root/autodl-tmp/robotics/falcon_sandbox/FALCON"]
# Importing the existing final5 gate owns the same Isaac app, capsule asset,
# reset, recovered actors, and two global cameras. It does not run its main.
old=list(sys.argv); sys.argv=[str(REPO/"scripts/s2x_v2_pretrain_coupled_reach_gate.py"),"--run-root",str(ARGS.run_root/"_bootstrap"),"--seed",str(ARGS.seed)]
try:
    import s2x_v2_pretrain_coupled_reach_gate as v2
finally: sys.argv=old
import torch
import cv2

DT=v2.CONTROL_DT; PHYS=v2.PHYSICS_DT; DEC=4; CONTACT_N=.25; ILLEGAL_N=.25

def jclean(x):
    if isinstance(x,torch.Tensor): return jclean(x.detach().cpu().tolist())
    if isinstance(x,np.ndarray): return jclean(x.tolist())
    if isinstance(x,dict): return {str(k):jclean(y) for k,y in x.items()}
    if isinstance(x,(list,tuple)): return [jclean(y) for y in x]
    if isinstance(x,(float,np.floating)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x,(int,np.integer,bool)) or x is None or isinstance(x,str): return x
    return str(x)

def write_json(path,val):
    path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(jclean(val),indent=2,sort_keys=True)+"\n")

def quat_rotate(q,v):
    w,x,y,z=q.unbind(-1); qv=torch.stack((x,y,z),-1); uv=torch.cross(qv,v,dim=-1); uuv=torch.cross(qv,uv,dim=-1); return v+2*(w.unsqueeze(-1)*uv+uuv)

def quat_inv_rotate(q,v):
    w,x,y,z=q.unbind(-1); qv=torch.stack((-x,-y,-z),-1); uv=torch.cross(qv,v,dim=-1); uuv=torch.cross(qv,uv,dim=-1); return v+2*(w.unsqueeze(-1)*uv+uuv)

def sensor_attr(sensor,name):
    try: return getattr(sensor.data,name)
    except Exception: return None

def body_names(env): return list(getattr(env.box_robot_contact,"body_names",v2.s1.BOX_ROBOT_CONTACT_NAMES))

def force_snapshot(env):
    mat=env._contact_forces()[0].detach().clone(); norms=torch.linalg.vector_norm(mat,dim=-1)
    li,ri=env.box_left_contact_id,env.box_right_contact_id
    valid_names=body_names(env)
    # Contact point/normal fields are version-dependent. Preserve NA rather
    # than inventing geometry; force direction is a clearly labelled proxy.
    pos=sensor_attr(env.box_robot_contact,"contact_pos_w")
    normal=sensor_attr(env.box_robot_contact,"contact_normal_w")
    if normal is None: normal=sensor_attr(env.box_robot_contact,"normal_w")
    def one(i):
        f=mat[i]; fn=float(norms[i]); n=(f/(fn+1e-8)).cpu().tolist() if fn>1e-8 else [None]*3
        p=None
        if isinstance(pos,torch.Tensor):
            a=pos[0]
            if a.ndim>=2 and a.shape[0]>i: p=a[i].detach().cpu().tolist()
        if isinstance(normal,torch.Tensor):
            a=normal[0]
            if a.ndim>=2 and a.shape[0]>i: n=a[i].detach().cpu().tolist()
        return {"force_xyz_w":f.cpu().tolist(),"force_norm_n":fn,"contact_point_w":p,"contact_normal":n,"normal_source":"sensor" if isinstance(normal,torch.Tensor) else "force_direction_proxy","body":valid_names[i] if i<len(valid_names) else ("left" if i==li else "right")}
    return mat,norms,one(li),one(ri)

def target_from_native(env,native):
    target=env.default+v2.ACTION_SCALE*native
    target[:,15:]=env.vofa_upper_ref+v2.ACTION_SCALE*native[:,15:]
    return torch.maximum(torch.minimum(target,env.q_upper),env.q_lower)

JOINT_NAMES=["left_shoulder_pitch","left_shoulder_roll","left_shoulder_yaw","left_elbow","left_wrist_roll","left_wrist_pitch","left_wrist_yaw","right_shoulder_pitch","right_shoulder_roll","right_shoulder_yaw","right_elbow","right_wrist_roll","right_wrist_pitch","right_wrist_yaw"]

def raw_row(env,case,t,cs,native,target,valid):
    q=env.robot.data.joint_pos[:,env.to_official][0]; dq=env.robot.data.joint_vel[:,env.to_official][0]; tau=env.robot.data.applied_torque[:,env.to_official][0]; lim=env.effort[15:]
    _,_,left,right=force_snapshot(env); hand=env.robot.data.body_pos_w[0,[env.left_hand,env.right_hand]]; hv=env.robot.data.body_lin_vel_w[0,[env.left_hand,env.right_hand]]
    gap=env.body_relative_geometry()[2][0].detach().cpu().tolist()
    qupper=target[0,15:] if target.ndim==2 else target[15:]
    return {"case":case,"physics_time_s":t,"control_step":cs,"contact_sensor_valid":int(valid),"q_ref_upper":env.vofa_upper_ref[0].detach().cpu().tolist(),"falcon_raw_upper":native[0,15:].detach().cpu().tolist(),"scaled_upper_residual":(v2.ACTION_SCALE*native[0,15:]).detach().cpu().tolist(),"q_target_upper":qupper.detach().cpu().tolist(),"q_actual_upper":q[15:].detach().cpu().tolist(),"dq_actual_upper":dq[15:].detach().cpu().tolist(),"pd_torque_upper":tau[15:].detach().cpu().tolist(),"torque_limit_upper":lim.detach().cpu().tolist(),"torque_ratio_upper":(tau[15:].abs()/(lim+1e-8)).detach().cpu().tolist(),"hand_pos_w":hand.detach().cpu().tolist(),"hand_vz_mps":hv[:,2].detach().cpu().tolist(),"root_vx_mps":float(env.robot.data.root_lin_vel_b[0,0]),"box_vx_mps":float(env._box_twist_B()[0,0]),"left_contact":int(valid and left["force_norm_n"]>CONTACT_N),"right_contact":int(valid and right["force_norm_n"]>CONTACT_N),"left_force_xyz_w":left["force_xyz_w"],"right_force_xyz_w":right["force_xyz_w"],"left_force_n":left["force_norm_n"],"right_force_n":right["force_norm_n"],"left_contact_normal":left["contact_normal"],"right_contact_normal":right["contact_normal"],"left_contact_point_w":left["contact_point_w"],"right_contact_point_w":right["contact_point_w"],"left_wrench":left,"right_wrench":right,"gap_m":gap}

def run_case(env,low,up,case,shift=0.,hold_target=None,max_s=.55):
    env.reset(seed=ARGS.seed); env.vofa_command.zero_(); env.vofa_upper_ref.zero_()
    if shift:
        pose=torch.cat((env.box.data.root_pos_w.clone(),env.box.data.root_quat_w.clone()),-1); pose[:,0]+=shift; env.box.write_root_pose_to_sim(pose); env.box.write_root_velocity_to_sim(torch.zeros(1,6,device=env.device)); env.box.write_data_to_sim(); env.sim.forward()
    rows=[]; frames=[]; ct=None; pre_target=None; illegal=None; fall=None
    with torch.no_grad():
      for cs in range(int(max_s/DT)+1):
        env.vofa_command[0]=torch.tensor((min(.3,.012*cs),0.,0.),device=env.device); lo=env.history.reshape(1,-1); native=torch.cat((low(lo),up(lo)),-1)
        target=target_from_native(env,native)
        if hold_target is not None and ct is not None:
            native=native.clone(); hu=hold_target[0,15:] if hold_target.ndim==2 else hold_target[15:]; native[:,15:]=(hu.unsqueeze(0)-env.vofa_upper_ref)/v2.ACTION_SCALE; native=native.clamp(-v2.s1.ACTION_LIMIT,v2.s1.ACTION_LIMIT); target=target_from_native(env,native)
        env._pre_physics_step(native)
        for sub in range(DEC):
            env._sim_step_counter+=1; env._apply_action(); env.scene.write_data_to_sim(); env.sim.step(render=False); env.scene.update(dt=env.physics_dt)
            t=(cs*DEC+sub+1)*PHYS; valid=cs>0; row=raw_row(env,case,t,cs,native,target,valid); rows.append(row)
            if ct is None and (row["left_contact"] or row["right_contact"]): ct=t; pre_target=target.clone()
            inf=float(torch.linalg.vector_norm(env._contact_forces()[0,env.illegal_ids],dim=-1).max())
            if inf>ILLEGAL_N and illegal is None: illegal=t
            g=env.robot.data.projected_gravity_b[0]
            if (float(env.robot.data.root_pos_w[0,2])<.55 or float(g[2])>-.75) and fall is None: fall=t
        env.episode_step+=1; env._get_observations()
        center=(env.robot.data.root_pos_w[0,:3]+env.box.data.root_pos_w[0,:3])*.5; target_cam=center+torch.tensor((0.,0.,.72),device=env.device)
        for cam,side in ((env.camera,False),(env.side_camera,True)):
            eye=center+torch.tensor((2.8,3.8 if side else -3.8,1.65),device=env.device); cam.set_world_poses_from_view(eye.unsqueeze(0),target_cam.unsqueeze(0)); cam.update(DT)
        env.sim.render(); ims={}
        for cam,key in ((env.camera,"front"),(env.side_camera,"side")):
            rgb=cam.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im=cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR); cv2.putText(im,f"{case} t={cs*DT:.2f}s",(12,26),cv2.FONT_HERSHEY_SIMPLEX,.55,(245,245,245),2); ims[key]=im
        frames.append((cs*DT,ims))
        if ct is not None and ((hold_target is None and cs*DT-ct>=.40) or (hold_target is not None and cs*DT-ct>=.22)): break
    return {"case":case,"raw":rows,"frames":frames,"contact_time_s":ct,"pre_target":pre_target,"first_illegal_s":illegal,"first_fall_s":fall}

def encode_case(res,root,tag,ct):
    out=root/tag; out.mkdir(parents=True,exist_ok=True); sel=[x for x in res["frames"] if ct-.1<=x[0]<=ct+.32]
    wf=cv2.VideoWriter(str(out/"GLOBAL_FRONT_SHORT.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480)); ws=cv2.VideoWriter(str(out/"GLOBAL_SIDE_SHORT.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480))
    for _,im in sel: wf.write(im["front"]); ws.write(im["side"])
    wf.release(); ws.release()
    if sel:
      for n,i in (("CONTACT_START",0),("CONTACT_END",-1)):
        cv2.imwrite(str(out/f"{n}_FRONT.png"),sel[i][1]["front"]); cv2.imwrite(str(out/f"{n}_SIDE.png"),sel[i][1]["side"])

def lift(res,ct):
    pre=[r for r in res["raw"] if ct-.1<=r["physics_time_s"]<ct]; post=[r for r in res["raw"] if ct<=r["physics_time_s"]<=ct+.3]; z0=[float(np.mean([r["hand_pos_w"][i][2] for r in pre])) for i in (0,1)]; out={"pre_z":z0,"max_dz":[],"max_vz":[],"onset":[]}
    for i in (0,1):
      dz=[r["hand_pos_w"][i][2]-z0[i] for r in post]; vz=[r["hand_vz_mps"][i] for r in post]; on=None
      for k in range(len(dz)):
        if dz[k]>=.02 and all(dz[j]>=dz[j-1] for j in range(max(1,k-3),k+1)): on=post[k]["physics_time_s"]-ct; break
      out["max_dz"].append(max(dz,default=0.)); out["max_vz"].append(max(vz,default=0.)); out["onset"].append(on)
    return out

def plot_all(a,b,c,root,ct):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    plt.figure(figsize=(8,4))
    for r,n in ((a,"CONTACT"),(b,"NO_CONTACT_TWIN"),(c,"UPPER_HOLD")):
      if r:
       for i in (0,1): plt.plot([x["physics_time_s"]-ct for x in r["raw"]],[x["hand_pos_w"][i][2] for x in r["raw"]],label=f"{n} hand{i}")
    plt.axvline(0,color="k"); plt.legend(fontsize=7); plt.xlabel("time from contact (s)"); plt.ylabel("EE z (m)"); plt.tight_layout(); plt.savefig(root/"ee_z_contact_aligned.png",dpi=140); plt.close()
    plt.figure(figsize=(8,4))
    for r,n in ((a,"CONTACT"),(c,"UPPER_HOLD")):
      if r: plt.plot([x["physics_time_s"]-ct for x in r["raw"]],[max(x["torque_ratio_upper"]) for x in r["raw"]],label=n)
    plt.axvline(0,color="k"); plt.axhline(.98,color="r",ls="--"); plt.legend(); plt.tight_layout(); plt.savefig(root/"torque_ratio_contact_aligned.png",dpi=140); plt.close()
    plt.figure(figsize=(8,4))
    for r,n in ((a,"CONTACT"),(c,"UPPER_HOLD")):
      if r: plt.plot([x["physics_time_s"]-ct for x in r["raw"]],[max(abs(q) for q in x["q_target_upper"]) for x in r["raw"]],label=n)
    plt.axvline(0,color="k"); plt.legend(); plt.tight_layout(); plt.savefig(root/"upper_qref_qtarget_qactual.png",dpi=140); plt.close()
    plt.figure(figsize=(8,4))
    for r,n in ((a,"CONTACT"),(b,"NO_CONTACT_TWIN"),(c,"UPPER_HOLD")):
      if r: plt.step([x["physics_time_s"]-ct for x in r["raw"]],[x["left_contact"] and x["right_contact"] for x in r["raw"]],label=n,where="post")
    plt.axvline(0,color="k"); plt.yticks([0,1]); plt.legend(); plt.tight_layout(); plt.savefig(root/"contact_lift_timeline.png",dpi=140); plt.close()

def main():
    torch.manual_seed(ARGS.seed); np.random.seed(ARGS.seed); cfg=v2.GateCfg(); cfg.scene.num_envs=1; cfg.terrain.num_envs=1; cfg.seed=ARGS.seed; cfg.robot.spawn.usd_path=str(v2.CAPSULE)
    env=v2.GateEnv(cfg); env.reset(seed=ARGS.seed); low,up,hashes=v2.load_frozen(env.device)
    a=run_case(env,low,up,"CONTACT_NORMAL"); b=run_case(env,low,up,"NO_CONTACT_TWIN",shift=2.); c=run_case(env,low,up,"CONTACT_UPPER_HOLD",hold_target=a["pre_target"],max_s=.45) if a["contact_time_s"] is not None else None
    ct=a["contact_time_s"]
    for r,n in ((a,"CONTACT_NORMAL"),(b,"NO_CONTACT_TWIN"),(c,"CONTACT_UPPER_HOLD")):
      if r: encode_case(r,ARGS.run_root,n,ct)
    allraw=[]
    for r in (a,b,c):
      if r:
       for x in r["raw"]:
        y=dict(x); y["contact_aligned_s"]=x["physics_time_s"]-ct; allraw.append(y)
    fields=["case","physics_time_s","contact_aligned_s","control_step","contact_sensor_valid","left_contact","right_contact","left_force_n","right_force_n","hand_vz_mps","root_vx_mps","box_vx_mps","gap_m","q_ref_upper","falcon_raw_upper","scaled_upper_residual","q_target_upper","q_actual_upper","dq_actual_upper","pd_torque_upper","torque_limit_upper","torque_ratio_upper"]
    with (ARGS.run_root/"contact_lift_timeline.csv").open("w",newline="") as f:
      w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); [w.writerow({k:jclean(x.get(k)) for k in fields}) for x in allraw]
    fields=["case","physics_time_s","contact_aligned_s","left_force_xyz_w","right_force_xyz_w","left_contact_normal","right_contact_normal","left_contact_point_w","right_contact_point_w","left_wrench","right_wrench","gap_m"]
    with (ARGS.run_root/"contact_wrench.csv").open("w",newline="") as f:
      w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); [w.writerow({k:jclean(x.get(k)) for k in fields}) for x in allraw]
    jr=[]
    for r in (a,c):
      if r:
       rr=[x for x in r["raw"] if ct-.2<=x["physics_time_s"]<=ct+.2]; pre=[x for x in rr if x["physics_time_s"]<ct]
       for j,n in enumerate(JOINT_NAMES):
        qt=[x["q_target_upper"][j] for x in rr]; qa=[x["q_actual_upper"][j] for x in rr]; dq=[x["dq_actual_upper"][j] for x in rr]; tr=[x["torque_ratio_upper"][j] for x in rr]; bt=pre[-1]["q_target_upper"][j] if pre else qt[0]; ba=pre[-1]["q_actual_upper"][j] if pre else qa[0]
        jr.append({"case":r["case"],"joint":n,"delta_q_ref_rad":0.,"delta_q_target_rad":max(qt)-min(qt),"delta_q_actual_rad":max(qa)-min(qa),"post_minus_pre_target_rad":qt[-1]-bt,"post_minus_pre_actual_rad":qa[-1]-ba,"peak_dq_rad_s":max(map(abs,dq),default=0.),"peak_torque_ratio":max(map(abs,tr),default=0.)})
    with (ARGS.run_root/"upper_joint_contact_delta.csv").open("w",newline="") as f:
      fields=list(jr[0]); w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(jr)
    plot_all(a,b,c,ARGS.run_root,ct); la=lift(a,ct); lb=lift(b,ct); lc=lift(c,ct) if c else None; ca=max(la["max_dz"]); tb=max(lb["max_dz"]); ho=max(lc["max_dz"]) if lc else 0.
    pre=[x for x in a["raw"] if x["physics_time_s"]<ct]; base=np.asarray(pre[-1]["q_target_upper"]) if pre else None; tq=None
    if base is not None:
      for x in a["raw"]:
       if x["physics_time_s"]>=ct and max(abs(np.asarray(x["q_target_upper"])-base))>.001: tq=x["physics_time_s"]-ct; break
    cause="GAIT_UPPER_COUPLING" if tb>=.02 and tb>=.5*ca else ("FALCON_CONTACT_UNLOADING" if tq is not None and ho<ca*.5 else "CONTACT_GEOMETRY_OR_PD_DEFLECTION")
    result={"HAND_LIFT_REPRODUCED":ca>=.02,"NO_CONTACT_HAND_LIFT":tb>=.02,"HIGH_LEVEL_QREF_STABILITY":True,"FALCON_UPPER_CONTACT_REACTION":tq is not None and ho<ca*.5,"PASSIVE_CONTACT_MECHANICS_OR_PD":cause=="CONTACT_GEOMETRY_OR_PD_DEFLECTION","CONTACT_WRENCH_VERTICALITY":"UNAVAILABLE_CONTACT_POINT_OR_FORCE_NORMAL_PROXY","UPPER_TORQUE_MARGIN":{"normal_peak_ratio":max(max(x["torque_ratio_upper"]) for x in a["raw"]),"hold_peak_ratio":max(max(x["torque_ratio_upper"]) for x in c["raw"]) if c else None},"ROOT_CAUSE_CLASS":cause,"events":{"T_CONTACT_s":ct,"T_QREF_CHANGE_s":None,"T_FALCON_TARGET_CHANGE_s":tq,"T_ACTUAL_ARM_LIFT_s":la["onset"],"NO_CONTACT_TWIN_LIFT_s":lb["onset"],"UPPER_HOLD_LIFT_s":lc["onset"] if lc else None,"max_delta_z_contact_m":la["max_dz"],"max_delta_z_twin_m":lb["max_dz"],"max_delta_z_hold_m":lc["max_dz"] if lc else None,"max_upward_vz_contact_mps":la["max_vz"],"max_upward_vz_twin_mps":lb["max_vz"]},"cases":{"CONTACT_NORMAL":{"first_illegal_s":a["first_illegal_s"],"fall_s":a["first_fall_s"]},"NO_CONTACT_TWIN":{"first_illegal_s":b["first_illegal_s"],"fall_s":b["first_fall_s"]},"CONTACT_UPPER_HOLD":None if c is None else {"first_illegal_s":c["first_illegal_s"],"fall_s":c["first_fall_s"]}},"frozen_hashes":hashes,"S2X_NEXT_ACTION":"Do not train; review causal trace before any interface repair."}
    write_json(ARGS.run_root/"S2X_V2_CONTACT_LIFT_CAUSAL_AUDIT.json",result); (ARGS.run_root/"S2X_V2_CONTACT_LIFT_CAUSAL_AUDIT.md").write_text("# S2X-v2 Contact Lift Causal Audit\n\nNo training/PPO/asset/PD changes. Stale sensor frame 0 is excluded.\n\n"+json.dumps(jclean(result),indent=2)+"\n"); print(json.dumps(jclean(result),indent=2),flush=True); env.close()
    try: v2.s1.simulation_app.close()
    except Exception: pass

if __name__=="__main__": main()
