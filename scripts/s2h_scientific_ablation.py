#!/usr/bin/env python3
"""S2H scientific R0--R4 deterministic physics-only ablation.

One fresh headless Isaac process evaluates one (variant, seed) case. No PPO,
optimizer, rollout storage, BC, DAgger, MoE, camera, or video path is created.
The S2HP known-good S2D lifecycle is reused; only the already-frozen q-target
interface variants differ.
"""
from __future__ import annotations
import argparse, csv, importlib, json, math, os, sys, time
from pathlib import Path
import numpy as np

REPO=Path("/root/autodl-tmp/robotics/falcon-g1-access-push").resolve()
RUNS=REPO.parent/"runs"
FALCON=Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON")
LOWER=RUNS/"stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/lower_actor_recovered.pt"
S2HP=REPO/"scripts/s2hp_first_physx_step_bisection.py"
DT=.02; ACTION_SCALE=.25; MASS=5.; MU=.15
UPPER_NAMES=("left_shoulder_pitch_joint","left_shoulder_roll_joint","left_shoulder_yaw_joint","left_elbow_joint","left_wrist_roll_joint","left_wrist_pitch_joint","left_wrist_yaw_joint","right_shoulder_pitch_joint","right_shoulder_roll_joint","right_shoulder_yaw_joint","right_elbow_joint","right_wrist_roll_joint","right_wrist_pitch_joint","right_wrist_yaw_joint")
VARIANTS=("R0_RAW","R1_RATE","R2_RATE_ACC","R3_LATCH","R4_FORCE_SERVO")

P=argparse.ArgumentParser(); P.add_argument("--variant",choices=VARIANTS,required=True); P.add_argument("--seed",type=int,default=42); P.add_argument("--run-root",type=Path,required=True); P.add_argument("--seconds",type=float,default=5.0)
A=P.parse_args(); A.run_root=A.run_root.resolve(); A.run_root.mkdir(parents=True,exist_ok=True)
CASE=A.run_root/f"{A.variant}_seed{A.seed}"; CASE.mkdir(parents=True,exist_ok=True)
START=time.monotonic()

def clean(x):
    try:
        import torch
        if isinstance(x,torch.Tensor): return clean(x.detach().cpu().tolist())
    except Exception: pass
    if isinstance(x,np.ndarray): return clean(x.tolist())
    if isinstance(x,dict): return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)): return [clean(v) for v in x]
    if isinstance(x,(float,np.floating)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x,(int,np.integer,bool)) or x is None or isinstance(x,str): return x
    return str(x)
def dump(path,payload):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True); path.write_text(json.dumps(clean(payload),indent=2,sort_keys=True)+"\n")
def scalar(x,default=0.):
    try:
        import torch
        if isinstance(x,torch.Tensor): return float(x.detach().reshape(-1)[0].cpu())
    except Exception: pass
    try: return float(x)
    except Exception: return default

def import_s2hp_and_s2d():
    sys.path[:0]=[str(REPO/"src"),str(REPO/"scripts"),str(FALCON)]
    old=list(sys.argv); sys.argv=[str(S2HP),"--gate","P2","--run-root",str(CASE/"_s2hp_import"),"--seed",str(A.seed),"--num-envs","1"]
    try:
        s2hp=importlib.import_module("s2hp_first_physx_step_bisection")
        s2d=s2hp.import_s2d_task()
        return s2hp,s2d
    finally: sys.argv=old


def build_env(s2hp,s2d):
    limits=s2hp.load_s2hr_limits()
    Base=s2hp.make_contract_env_class(s2d)
    import torch
    class AblationEnv(Base):
        def __init__(self,cfg):
            super().__init__(cfg,"P3_FINAL_QTARGET_LIMITER" if A.variant in ("R2_RATE_ACC","R3_LATCH","R4_FORCE_SERVO") else "P2_CONTRACT_NO_ADAPTER",limits)
            self.s2h_variant=A.variant
            self.s2h_q_prev=torch.zeros(self.num_envs,14,device=self.device)
            self.s2h_v_prev=torch.zeros_like(self.s2h_q_prev)
            self.s2h_approach=torch.zeros(self.num_envs,2,device=self.device)
            self.s2h_latch=torch.zeros(self.num_envs,2,dtype=torch.bool,device=self.device)
            self.s2h_latch_dx=torch.zeros(self.num_envs,2,device=self.device)
            self.s2h_filter=torch.zeros(self.num_envs,2,device=self.device)
            self.s2h_eta=torch.zeros(self.num_envs,2,device=self.device)
            self.s2h_prev_qref=torch.zeros(self.num_envs,14,device=self.device)
            self.s2h_last_components={}
        def _set_stage_commands(self): self.actual_command.zero_()
        def reset_interface(self):
            self.s2h_q_prev.copy_(self.dynamic_upper_reference); self.s2h_v_prev.zero_(); self.s2h_approach.zero_(); self.s2h_latch.zero_(); self.s2h_latch_dx.zero_(); self.s2h_filter.zero_(); self.s2h_eta.zero_(); self.s2h_prev_qref.copy_(self.dynamic_upper_reference)
        def place_gap(self,gap):
            ids=self.robot._ALL_INDICES; n=int(ids.numel()); bp=self.box.data.root_pos_w[ids].clone(); bq=self.box.data.root_quat_w[ids].clone(); d=torch.zeros(n,3,device=self.device); d[:,0]=float(gap); bp += s2d.legacy.base.s1.quat_rotate(bq,d); self.box.write_root_pose_to_sim(torch.cat((bp,bq),-1),ids); self.box.write_root_velocity_to_sim(torch.zeros(n,6,device=self.device),ids); self.box.write_data_to_sim(); self.reference_box_pos[ids]=bp; self.reference_box_quat[ids]=bq; self.dynamic_upper_reference[ids]=self.seed_upper; self.set_upper_reference(self.dynamic_upper_reference); self.latest_s2d_obs=self._s2d_observations(True); self.reset_interface()
        def _pre_physics_step(self,actions):
            self._dynamic_reference_from_box(); self.actions=actions.clamp(-s2d.legacy.base.s1.ACTION_LIMIT,s2d.legacy.base.s1.ACTION_LIMIT); qref=self.dynamic_upper_reference; qraw=qref+s2d.legacy.base.s1.ACTION_SCALE*self.actions[:,15:]; qprev=self.s2h_q_prev; vprev=self.s2h_v_prev
            vraw=(qraw-qprev)/DT
            if self.s2h_variant=="R0_RAW": qcmd=qraw; v=vraw; acc=(v-vprev)/DT
            elif self.s2h_variant=="R1_RATE":
                vl=torch.as_tensor([limits[n]["velocity_candidates_rad_s"]["1.0"] for n in UPPER_NAMES],device=self.device,dtype=qraw.dtype); v=torch.clamp(vraw,-vl,vl); qcmd=qprev+v*DT; acc=(v-vprev)/DT
            else:
                vl=torch.as_tensor([limits[n]["velocity_candidates_rad_s"]["1.0"] for n in UPPER_NAMES],device=self.device,dtype=qraw.dtype); al=torch.as_tensor([limits[n]["acceleration_candidates_rad_s2"]["1.0"] for n in UPPER_NAMES],device=self.device,dtype=qraw.dtype); dv=torch.clamp(vraw-vprev,-al*DT,al*DT); v=torch.clamp(vprev+dv,-vl,vl); qcmd=qprev+v*DT; acc=(v-vprev)/DT
            qcmd=torch.maximum(torch.minimum(qcmd,self.q_upper[15:]),self.q_lower[15:]); target=self.default+s2d.legacy.base.s1.ACTION_SCALE*self.actions; target[:,15:]=qcmd; target=torch.maximum(torch.minimum(target,self.q_upper),self.q_lower); self.processed_actions=target[:,self.to_isaac]; self.s2h_last_components={"q_ref":qref.detach().clone(),"q_raw":qraw.detach().clone(),"q_cmd":qcmd.detach().clone(),"q_raw_rate":vraw.detach().clone(),"q_cmd_rate":v.detach().clone(),"q_cmd_acc":acc.detach().clone()}; self.s2h_q_prev.copy_(qcmd.detach()); self.s2h_v_prev.copy_(v.detach()); self._set_stage_commands(); self.episode_step += 1
    cfg=s2d.legacy.S1ZJEnvCfg(); cfg.scene.num_envs=1; cfg.seed=A.seed; cfg.episode_length_s=10.; cfg.observation_space=s2d.S2D_OBS_DIM; cfg.s1p_seed_record=s2d.legacy.SEED
    return AblationEnv(cfg),s2d

def surface(env,s2d):
    import torch
    left,right,angle,face=env._surface_state(); force=env._contact_forces()[:,[env.box_left_contact_id,env.box_right_contact_id]]; q=env.box.data.root_quat_w[:,None,:].expand(-1,2,-1).reshape(-1,4); fb=s2d.legacy.base.s1.quat_rotate_inverse(q,force.reshape(-1,3)).reshape(env.num_envs,2,3); raw=torch.linalg.vector_norm(force,dim=-1)>.25; legal=raw&(angle<=20.)&face&(torch.stack((left[:,0],right[:,0]),-1).abs()<=.035); return left,right,fb,legal

def teacher_upper(env,dx,s2d):
    import torch
    env._dynamic_reference_from_box(); qref=env.dynamic_upper_reference[0].detach().clone(); pd=torch.zeros(1,12,device=env.device); pd[0,0]=float(dx[0]); pd[0,6]=float(dx[1]); qteach=qref+torch.matmul(pd,env._dynamic_full_pose_pinv.T)[0]; qteach=torch.maximum(torch.minimum(qteach,env.q_upper[15:]),env.q_lower[15:]); return qref,torch.clamp((qteach-qref)/ACTION_SCALE,-1.,1.)

def update_approach(env,legal,force):
    import torch
    dx=env.s2h_approach[0].clone(); t=float(env.episode_step[0])*DT
    for i in range(2):
        if A.variant in ("R3_LATCH","R4_FORCE_SERVO") and bool(legal[0,i]) and not bool(env.s2h_latch[0,i]): env.s2h_latch[0,i]=True; env.s2h_latch_dx[0,i]=dx[i]
        if A.variant in ("R3_LATCH","R4_FORCE_SERVO") and bool(env.s2h_latch[0,i]): dx[i]=env.s2h_latch_dx[0,i]
        elif not bool(legal[0,i]): dx[i]=min(.05,t*.01)
    if A.variant=="R4_FORCE_SERVO" and bool(env.s2h_latch[0].all()):
        env.s2h_filter[0]=.8*env.s2h_filter[0]+.2*force; total=float(env.s2h_filter[0].sum()); diff=float(env.s2h_filter[0,1]-env.s2h_filter[0,0]); eta_c=float(np.clip(.0005*(4.-total),-.005,.005)); eta_d=float(np.clip(.0003*diff,-.003,.003)); env.s2h_eta[0]+=torch.tensor([eta_c+eta_d,eta_c-eta_d],device=env.device)*DT; env.s2h_eta[0].clamp_(-.005,.005); dx+=env.s2h_eta[0]
    env.s2h_approach[0]=dx; return dx

def load_official_lower(device):
    import torch
    from falcon_g1.s1_push_training import recovered_actor_branch,OFFICIAL_ONNX_SHA256
    payload=torch.load(LOWER,map_location="cpu",weights_only=False)
    if payload.get("official_onnx_sha256")!=OFFICIAL_ONNX_SHA256: raise RuntimeError("OFFICIAL_LOWER_PROVENANCE_MISMATCH")
    return recovered_actor_branch(payload).to(device).eval(),payload

def run():
    import torch
    s2hp,s2d=import_s2hp_and_s2d(); env,s2d=build_env(s2hp,s2d); env.set_box_load(MASS,MU); env.set_no_box_mode(False)
    lower,payload=load_official_lower(env.device)
    env.reset(seed=A.seed); env.place_gap(.050); env.reset_interface(); obs=env.latest_s2d_obs["lower"][:,:575].detach().clone(); initial_x=float(env.box.data.root_pos_w[0,0]); rows=[]; first={"left":None,"right":None,"bilateral":None}; terminated=False; reason="timeout_5s"; max_steps=int(round(A.seconds/DT)); wall0=time.monotonic()
    with torch.no_grad():
        for k in range(max_steps):
            t=k*DT; left,right,fb,legal=surface(env,s2d); force=fb[0,:,0].abs(); dx=update_approach(env,legal,force); qref,ua=teacher_upper(env,dx.detach().cpu().numpy(),s2d); la=lower(obs); actions=torch.cat((la,ua.unsqueeze(0)),dim=-1); out=env.step(actions); pre=env.s2h_last_components; obs=env.latest_s2d_obs["lower"][:,:575].detach().clone(); done=bool(out[2][0] or out[3][0]); tele=getattr(env,"pre_reset_telemetry",{}); left2,right2,fb2,legal2=surface(env,s2d); f2=fb2[0,:,0].abs(); both=bool(legal2[0].all());
            for name,hit in (("left",bool(legal2[0,0])),("right",bool(legal2[0,1])),("bilateral",both)):
                if first[name] is None and hit: first[name]=t
            qrawrate=pre["q_raw_rate"][0].detach().cpu().numpy(); qcmdrate=pre["q_cmd_rate"][0].detach().cpu().numpy(); qacc=pre["q_cmd_acc"][0].detach().cpu().numpy(); boxvx=float(env._box_twist_B()[0,0]); row={"time_s":t,"variant":A.variant,"seed":A.seed,"left_contact":int(legal2[0,0]),"right_contact":int(legal2[0,1]),"bilateral_contact":int(both),"left_force_N":float(f2[0]),"right_force_N":float(f2[1]),"force_sum_N":float(f2.sum()),"box_vx_mps":boxvx,"box_x_displacement_m":float(env.box.data.root_pos_w[0,0])-initial_x,"q_raw_rate_max_rad_s":float(np.max(np.abs(qrawrate))),"q_cmd_rate_max_rad_s":float(np.max(np.abs(qcmdrate))),"q_cmd_acc_max_rad_s2":float(np.max(np.abs(qacc))),"joint_torque_ratio_max":float(torch.max(torch.abs(env.robot.data.applied_torque[0,env.to_official])/(env.effort+1e-6)).detach().cpu()),"illegal":scalar(tele.get("illegal",0.)),"fall":float(done),"latch_L":int(env.s2h_latch[0,0]),"latch_R":int(env.s2h_latch[0,1]),"eta_L_m":float(env.s2h_eta[0,0]),"eta_R_m":float(env.s2h_eta[0,1])}; rows.append(row)
            if done: terminated=True; reason="terminated"; break
    # force-rate is derived from logged total pad force; no extra actuation or filter is introduced.
    force_rates=[abs(rows[i]["force_sum_N"]-rows[i-1]["force_sum_N"])/DT for i in range(1,len(rows))]
    bil=[r["bilateral_contact"] for r in rows]; longest=0.; cur=0.
    for b in bil: cur=cur+DT if b else 0.; longest=max(longest,cur)
    first_times=[v for v in (first["left"],first["right"]) if v is not None]; delay=abs(first["right"]-first["left"]) if first["left"] is not None and first["right"] is not None else None
    peak_single=max((r["left_force_N"] if r["left_contact"] and not r["right_contact"] else r["right_force_N"] if r["right_contact"] and not r["left_contact"] else 0.) for r in rows) if rows else 0.
    summary={"schema":"S2H_SCIENTIFIC_ABLATION_CASE_V1","variant":A.variant,"seed":A.seed,"physics":{"box_mass_kg":MASS,"box_friction":MU,"dynamic":True,"collision":True,"dimensions_m":[1.4,.7,.8],"command":[0.,0.,0.],"cameras":False,"render_products":False,"replicator":False,"pd_frozen":True,"action_scale":ACTION_SCALE},"survival_time_s":len(rows)*DT,"termination_reason":reason,"survival_timeout":not terminated,"longest_bilateral_contact_s":longest,"bilateral_fraction":float(np.mean(bil)) if bil else 0.,"peak_single_hand_force_N":peak_single,"peak_total_force_N":max((r["force_sum_N"] for r in rows),default=0.),"first_left_contact_s":first["left"],"first_right_contact_s":first["right"],"first_to_second_hand_contact_delay_s":delay,"peak_q_raw_rate_rad_s":max((r["q_raw_rate_max_rad_s"] for r in rows),default=0.),"peak_q_cmd_rate_rad_s":max((r["q_cmd_rate_max_rad_s"] for r in rows),default=0.),"peak_q_cmd_acceleration_rad_s2":max((r["q_cmd_acc_max_rad_s2"] for r in rows),default=0.),"peak_force_rate_N_s":max(force_rates,default=0.),"illegal_contact":bool(any(r["illegal"]>.5 for r in rows)),"illegal_contact_rate":float(np.mean([r["illegal"] for r in rows])) if rows else 0.,"fall":bool(any(r["fall"]>.5 for r in rows)),"box_preload_displacement_m":float(rows[-1]["box_x_displacement_m"] if rows else 0.),"box_vx_mean_mps":float(np.mean([r["box_vx_mps"] for r in rows])) if rows else 0.,"box_vx_max_mps":max((r["box_vx_mps"] for r in rows),default=0.),"control_steps":len(rows),"wall_time_s":time.monotonic()-wall0,"official_lower_source":str(LOWER.resolve()),"official_lower_sha256":payload.get("sha256",None),"scientific_result":"DETERMINISTIC_INTERFACE_ABLATION_ONLY"}
    with (CASE/"metrics_50Hz.csv").open("w",newline="") as f:
        if rows: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    dump(CASE/"summary.json",summary); dump(CASE/"config.json",{"variant":A.variant,"seed":A.seed,"official_lower":str(LOWER.resolve()),"no_ppo":True,"no_bc":True,"no_dagger":True,"no_moe":True,"same_reset_seed":A.seed,"max_seconds":A.seconds}); dump(A.run_root/"last_case_marker.json",{"variant":A.variant,"seed":A.seed,"status":"PASS","summary_path":str((CASE/"summary.json").resolve())}); (CASE/"DONE").write_text("DONE\n"); print(json.dumps(summary,indent=2),flush=True); return 0

if __name__=="__main__":
    try: rc=run()
    except BaseException as e:
        dump(CASE/"FAILURE.json",{"variant":A.variant,"seed":A.seed,"error":f"{type(e).__name__}:{e}","wall_time_s":time.monotonic()-START}); print(f"S2H_ABLATION_FAILURE:{type(e).__name__}:{e}",flush=True); rc=1
    os._exit(rc)
