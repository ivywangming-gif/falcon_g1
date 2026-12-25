#!/usr/bin/env python3
"""S2X V8 fresh G1 teacher deterministic-mean safety gate.

Fresh actor/critic objects are created with framework initialization.  No V5,
V6, V7, T1, or transferred checkpoint is loaded.  The frozen lower loop is
the verified official G1 FALCON ONNX lifecycle; the only high-level adapter is
the V8 reconstructed mapping specified by the task contract.
"""
from __future__ import annotations

import argparse
import csv
import copy
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
V6 = REPO / "scripts/s2x_vofa_g1_clean_teacher_v6.py"


def parse():
    p = argparse.ArgumentParser(); p.add_argument("--run-root", type=Path, required=True); p.add_argument("--seed", type=int, default=20260824); p.add_argument("--seconds", type=float, default=5.0); return p.parse_args()


A=parse(); A.run_root=A.run_root.resolve(); A.run_root.mkdir(parents=True,exist_ok=True)
os.environ["S2X_V6_RESET_UPPER_OLD"]="1"; os.environ["S2X_V6_BOX_CENTER_X"]="1.8"
sys.argv=["s2x_vofa_g1_clean_teacher_v6.py","--mode","gate","--run-root",str(A.run_root/"v6_import"),"--num-envs","1","--seed",str(A.seed)]


def load():
    spec=importlib.util.spec_from_file_location("v8_u0_v6",str(V6)); m=importlib.util.module_from_spec(spec); sys.modules[spec.name]=m; assert spec.loader is not None; spec.loader.exec_module(m); return m


def clean(x):
    if hasattr(x,"detach"): return clean(x.detach().cpu().tolist())
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,(np.floating,float)): return float(x)
    if isinstance(x,(np.integer,int,bool)) or x is None or isinstance(x,str): return x
    return str(x)


def install_v8_adapter(m, env):
    import types
    import torch
    prox=torch.as_tensor(m.PROXIMAL_ARM_UPPER_INDICES,device=env.device,dtype=torch.long)
    def pre(self, actions):
        if actions.shape[-1] != 11: raise RuntimeError(f"V8_ACTION_SHAPE:{actions.shape}")
        self.raw_high_action=actions.clone(); self.previous_physical_high_action=self.physical_high_action.clone()
        # Reconstructed from official config, deliberately explicit: no tanh,
        # slew limiter, or legacy residual scale.
        raw_cmd=actions[:,:3]
        command=torch.stack((0.7*raw_cmd[:,0], torch.zeros_like(raw_cmd[:,1]), 1.6*raw_cmd[:,2]),-1)
        command=torch.maximum(torch.minimum(command,torch.as_tensor(self.command_ranges.maximum,device=self.device)),torch.as_tensor(self.command_ranges.minimum,device=self.device))
        delta=0.25*actions[:,3:]
        qref=self.old_upper.clone(); qref[:,prox]=qref[:,prox]+delta
        qref_raw=qref.clone(); qref=torch.maximum(torch.minimum(qref,self.q_upper[15:]),self.q_lower[15:])
        self.command=command; self.q_ref_upper=qref; self.physical_high_action=torch.cat((command,delta),-1); self.previous_physical_high_action=self.previous_physical_high_action
        self.clip_fraction=((command!=raw_cmd).any(-1).float()+(qref!=qref_raw).any(-1).float())/2
        frame=self._native_frame(); self.native_history=torch.roll(self.native_history,shifts=-1,dims=1); self.native_history[:,-1]=frame
        self.native_action=self.low_policy(self.native_history.reshape(self.num_envs,-1))
        target=self.default.unsqueeze(0).expand(self.num_envs,-1).clone(); target[:,:15]=self.default[:15]+.25*self.native_action[:,:15]; target[:,15:]=self.q_ref_upper+.25*self.native_action[:,15:]
        target=torch.maximum(torch.minimum(target,self.q_upper),self.q_lower); self.processed_actions=target[:,self.to_isaac]
    env._pre_physics_step=types.MethodType(pre,env)


def marker(m):
    from isaaclab import sim as sim_utils
    red=sim_utils.PreviewSurfaceCfg(diffuse_color=(.92,.02,.02),opacity=.38); pinmat=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.,.03,.03),opacity=.95)
    d=sim_utils.CylinderCfg(radius=.30,height=.008,axis="Z",visual_material=red,collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False)); p=sim_utils.CylinderCfg(radius=.035,height=.16,axis="Z",visual_material=pinmat,collision_props=sim_utils.CollisionPropertiesCfg(collision_enabled=False))
    d.func("/World/S2X_V8_U0Goal",d,translation=(3.,0.,.004)); p.func("/World/S2X_V8_U0GoalPin",p,translation=(3.,0.,.08))


def frames(m,env,label):
    import cv2, torch
    center=torch.tensor([1.5,0.,.6],device=env.device); fe=center+torch.tensor([3.7,3.8,2.0],device=env.device); se=center+torch.tensor([0.,4.8,1.7],device=env.device)
    env.front_camera.set_world_poses_from_view(fe[None],center[None]); env.side_camera.set_world_poses_from_view(se[None],center[None]); env.front_camera.update(m.CONTROL_DT); env.side_camera.update(m.CONTROL_DT); env.sim.render(); out=[]
    for c in (env.front_camera,env.side_camera):
        im=c.data.output["rgb"][0].detach().cpu().numpy()[...,:3].astype(np.uint8); im=cv2.cvtColor(im,cv2.COLOR_RGB2BGR); cv2.putText(im,f"S2X V8 {label} | GOAL=(3,0) r=.30",(8,24),cv2.FONT_HERSHEY_SIMPLEX,.42,(255,255,255),2,cv2.LINE_AA); out.append(im)
    return out


def run_case(m,env,actor,label,box_x,seconds,out,action_kind):
    import cv2, torch
    env.box_center_x=float(box_x); env.reset(seed=A.seed); out.mkdir(parents=True,exist_ok=True)
    fw=cv2.VideoWriter(str(out/(label+"_FRONT.mp4")),cv2.VideoWriter_fourcc(*"mp4v"),50,(640,480)); sw=cv2.VideoWriter(str(out/(label+"_SIDE.mp4")),cv2.VideoWriter_fourcc(*"mp4v"),50,(640,480))
    im=frames(m,env,label+" RESET"); cv2.imwrite(str(out/"RESET_FRONT.png"),im[0]); cv2.imwrite(str(out/"RESET_SIDE.png"),im[1]);
    rows=[]; obs=env._get_observations(); done_t=None; actor.eval(); steps=int(round(seconds/m.CONTROL_DT)); z=[]; qref=[]; qact=[]; dqs=[]; sats=[]
    with torch.no_grad():
        for k in range(steps):
            if action_kind=="official":
                raw=torch.zeros((1,11),device=env.device); raw[:,0]=(.3/.7)
            else: raw=actor(obs["policy"])
            obs,reward,term,trunc,_=env.step(raw); t=(k+1)*m.CONTROL_DT; done=bool((term|trunc)[0]); sph=env._sphere_centers()[0].detach().cpu().numpy(); root=env.robot.data.root_pos_w[0].detach().cpu().numpy(); rv=env.robot.data.root_lin_vel_b[0].detach().cpu().numpy(); bp=env.box.data.root_pos_w[0].detach().cpu().numpy(); bv=env.box.data.root_lin_vel_w[0].detach().cpu().numpy(); q=env.robot.data.joint_pos[:,env.to_official][0].detach().cpu().numpy(); dq=env.robot.data.joint_vel[:,env.to_official][0].detach().cpu().numpy();
            z.append(sph[:,2]); qref.append(env.q_ref_upper[0].detach().cpu().numpy()); qact.append(q[15:]); dqs.append(dq[15:]); sats.append(float((torch.abs(env.robot.data.computed_torque[0,env.to_official])/env.effort).max()) if hasattr(env.robot.data,"computed_torque") else 0.0)
            matrix=env._box_contact_matrix()[0].detach().cpu().numpy(); lv=matrix[env.left_contact_id]; rr=matrix[env.right_contact_id]; ln=float(np.linalg.norm(lv)); rn=float(np.linalg.norm(rr)); left=ln>m.CONTACT_THRESHOLD_N; right=rn>m.CONTACT_THRESHOLD_N; illegal=float(np.linalg.norm(matrix[env.illegal_ids.detach().cpu().numpy()],axis=-1).max()) if env.illegal_ids.numel() else 0.; dist=np.linalg.norm(sph-bp[None,:],axis=1); reach=float(2*np.exp(-dist[0]**2/4)*np.exp(-dist[1]**2/4)/(np.exp(-dist[0]**2/4)+np.exp(-dist[1]**2/4)+1e-8)); goal=np.asarray([3.,0.]); align=float(np.dot((bp[:2]-root[:2])/max(np.linalg.norm(bp[:2]-root[:2]),1e-8),(goal-bp[:2])/max(np.linalg.norm(goal-bp[:2]),1e-8)))
            rows.append({"step":k,"time_s":t,"raw_vx":float(raw[0,0]),"raw_vy":float(raw[0,1]),"raw_wz":float(raw[0,2]),"raw_upper_l2":float(torch.linalg.vector_norm(raw[0,3:])),"physical_vx":float(env.command[0,0]),"physical_vy":float(env.command[0,1]),"physical_wz":float(env.command[0,2]),"root_vx":float(rv[0]),"root_x":float(root[0]),"root_y":float(root[1]),"root_z":float(root[2]),"box_x":float(bp[0]),"box_vx":float(bv[0]),"box_displacement":float(bp[0]-float(box_x)),"sphere_L_z":float(sph[0,2]),"sphere_R_z":float(sph[1,2]),"sphere_L_x":float(sph[0,0]),"sphere_R_x":float(sph[1,0]),"left_distance":float(dist[0]),"right_distance":float(dist[1]),"reach":reach,"alignment_cos":align,"left_contact":int(left),"right_contact":int(right),"bilateral":int(left and right),"left_force":ln,"right_force":rn,"illegal_force":illegal,"terminated":int(done)})
            im=frames(m,env,f"{label} t={t:.2f}s root_vx={rv[0]:+.3f}"); fw.write(im[0]); sw.write(im[1]);
            if done: done_t=t; cv2.imwrite(str(out/"TERMINATION_FRONT.png"),im[0]); cv2.imwrite(str(out/"TERMINATION_SIDE.png"),im[1]); break
    fw.release(); sw.release();
    with (out/"metrics.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    zz=np.asarray(z); qq=np.asarray(qref); qa=np.asarray(qact); dd=np.asarray(dqs)
    result={"label":label,"action_kind":action_kind,"duration_s":len(rows)*m.CONTROL_DT,"termination_s":done_t,"fall":done_t is not None,"root_vx_last2s":float(np.mean([r["root_vx"] for r in rows[-100:]])) if rows else None,"root_vx_mean":float(np.mean([r["root_vx"] for r in rows])) if rows else None,"sphere_z_ptp_m":zz.ptp(0).tolist() if len(zz) else None,"sphere_z_rms_m":np.sqrt(np.mean((zz-zz.mean(0))**2,0)).tolist() if len(zz) else None,"proximal_dq_rms":float(np.sqrt(np.mean(dd[:,[0,1,2,3,7,8,9,10]]**2))) if len(dd) else None,"wrist_dq_rms":float(np.sqrt(np.mean(dd[:,[4,5,6,11,12,13]]**2))) if len(dd) else None,"q_ref_rms":float(np.sqrt(np.mean((qq-qq[0])**2))) if len(qq) else None,"torque_saturation_fraction":float(np.mean(np.asarray(sats)>=.99)) if sats else None,"max_torque_ratio":float(max(sats,default=0.)),"first_contact_s":next((r["time_s"] for r in rows if r["left_contact"] or r["right_contact"]),None),"bilateral_fraction":float(np.mean([r["bilateral"] for r in rows])) if rows else 0.,"box_displacement_m":rows[-1]["box_displacement"] if rows else 0.,"front_video":str(out/(label+"_FRONT.mp4")),"side_video":str(out/(label+"_SIDE.mp4"))}
    (out/"SUMMARY.json").write_text(json.dumps(result,indent=2)+"\n"); return result


def main():
    m=load(); import torch
    env=m.build_env(1,"gate"); marker(m); install_v8_adapter(m,env); torch.manual_seed(A.seed); np.random.seed(A.seed)
    actor=m.V6Actor().to(env.device).eval(); actor_init=copy.deepcopy(actor.state_dict())
    root=A.run_root/"FRESH_U0_GATE"; root.mkdir(parents=True,exist_ok=True)
    official=run_case(m,env,actor,"OFFICIAL_BASELINE",6.0,3.0,root/"OFFICIAL_BASELINE","official")
    fresh=run_case(m,env,actor,"FRESH_MEAN",1.8,A.seconds,root/"FRESH_MEAN","mean")
    # Minimal adaptation is allowed only after the untouched default init is
    # unsafe; it is recorded and never silently applied before this decision.
    adapted=None; mode="FRAMEWORK_DEFAULT"
    unsafe=bool(fresh["fall"] or (fresh.get("sphere_z_ptp_m") and official.get("sphere_z_ptp_m") and max(fresh["sphere_z_ptp_m"])-max(official["sphere_z_ptp_m"])>.010) or (fresh.get("root_vx_last2s") is not None and fresh["root_vx_last2s"]<-.10))
    if unsafe:
        last=actor.network[-1]; torch.nn.init.zeros_(last.bias); last.weight.data.mul_(.01); mode="MINIMAL_FINAL_HEAD_ZERO_BIAS_WEIGHT_0P01"; adapted=run_case(m,env,actor,"FRESH_MEAN_ADAPTED",1.8,A.seconds,root/"FRESH_MEAN_ADAPTED","mean")
    result={"actor_init_mode":mode,"architecture":{"actor":[53,256,128,128,11],"critic":[67,256,256,128,1]},"official_baseline":official,"fresh_mean":fresh,"adapted":adapted,"fresh_u0_stability":"PASS" if (adapted or fresh)["fall"] is False else "FAIL","no_checkpoint_loaded":True}
    (A.run_root/"FRESH_U0_GATE.json").write_text(json.dumps(result,indent=2)+"\n"); env.close(); m.simulation_app.close(); print(json.dumps(clean(result),indent=2))


if __name__=="__main__":
    try: main()
    except Exception as e:
        (A.run_root/"FRESH_U0_GATE_FAILURE.json").write_text(json.dumps({"type":type(e).__name__,"error":str(e)},indent=2)); raise
