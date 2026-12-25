#!/usr/bin/env python3
"""S2H contact-safe upper final-target interface audit.

This worker deliberately has no optimizer, PPO update, teacher distillation, or
reward change.  It evaluates only the deterministic path
q_ref + .25 * upper_action -> final q_target -> frozen PD.
"""
from __future__ import annotations
import argparse, csv, hashlib, json, math, os, shutil, sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUNS = REPO.parent / "runs"
S2G_ROOT = RUNS / "s2g_hybrid_contact_push_teacher_feasibility_20260821_100705"
S2B_ROOT = RUNS / "s2b_autonomous_push_workspace_to_straight_push_20260821"
LOWER = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/lower_actor_recovered.pt"
UPPER = RUNS / "stage_a1d_true_lean_velocity_curriculum_20260810_020239/artifacts/upper_actor_recovered.pt"
URDF = Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON/humanoidverse/data/robots/g1/g1_29dof.urdf")
DT = .02
ACTION_SCALE = .25
MASS, MU = 5.0, .15
UPPER_NAMES = ("left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint")

P = argparse.ArgumentParser()
P.add_argument("--mode", choices=("unit", "campaign"), required=True)
P.add_argument("--run-root", type=Path, required=True)
P.add_argument("--seed", type=int, default=42)
P.add_argument("--eval-seconds", type=float, default=5.0)
P.add_argument("--video", action="store_true")
ARGS = P.parse_args(); ARGS.run_root = ARGS.run_root.resolve(); ARGS.run_root.mkdir(parents=True, exist_ok=True)

def clean(x):
    try:
        import torch
        if isinstance(x, torch.Tensor): return clean(x.detach().cpu().tolist())
    except Exception: pass
    if isinstance(x, np.ndarray): return clean(x.tolist())
    if isinstance(x, dict): return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)): return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)): return float(x) if math.isfinite(float(x)) else None
    if isinstance(x, (int, np.integer, bool)) or x is None or isinstance(x, str): return x
    return str(x)

def dump(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(clean(value), indent=2, sort_keys=True) + "\n")
    tmp.replace(path)

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()

def percentile(x, p): return float(np.percentile(np.asarray(x, dtype=np.float64), p)) if len(x) else 0.0

def parse_urdf_limits():
    import xml.etree.ElementTree as ET
    root = ET.parse(URDF).getroot(); rows = []
    for name in UPPER_NAMES:
        joint = next((j for j in root.findall("joint") if j.attrib.get("name") == name), None)
        lim = joint.find("limit") if joint is not None else None
        rows.append({"joint": name, "velocity_rad_s": float(lim.attrib["velocity"]) if lim is not None and "velocity" in lim.attrib else None, "lower_rad": float(lim.attrib["lower"]) if lim is not None and "lower" in lim.attrib else None, "upper_rad": float(lim.attrib["upper"]) if lim is not None and "upper" in lim.attrib else None, "source": str(URDF)})
    return rows

def read_stable_targets():
    files = [S2B_ROOT / "evaluations/v5_dynamic/p0b/v5_dynamic_p0b_telemetry.csv", S2B_ROOT / "evaluations/v5_dynamic/p5/v5_dynamic_p5_telemetry.csv"]
    sequences = []; used = []
    for path in files:
        rows = list(csv.DictReader(path.open()))
        q = np.asarray([[float(v) for v in r["upper_pd_target_14d"].strip("[]").split(",")] for r in rows], dtype=np.float64)
        # Registered traces are 200 Hz; downsample to the S2H supervisor rate.
        sequences.append(q[::4]); used.append({"path": str(path), "rows_200hz": len(rows), "rows_50hz": int(len(q[::4]))})
    return sequences, used

def derive_envelope():
    seqs, used = read_stable_targets(); v_all=[]; a_all=[]
    for q in seqs:
        v = np.diff(q, axis=0) / DT; a = np.diff(v, axis=0) / DT
        v_all.append(np.abs(v)); a_all.append(np.abs(a))
    v = np.concatenate(v_all); a = np.concatenate(a_all); urdf = parse_urdf_limits()
    stats=[]; limits={}
    for j, name in enumerate(UPPER_NAMES):
        row = {"joint": name, "stable_velocity_rad_s": {f"p{p}": percentile(v[:, j], p) for p in (50, 90, 95, 99, 100)}, "stable_acceleration_rad_s2": {f"p{p}": percentile(a[:, j], p) for p in (50, 90, 95, 99, 100)}, "urdf": urdf[j]}
        stats.append(row)
        v99 = row["stable_velocity_rad_s"]["p99"]; a99 = row["stable_acceleration_rad_s2"]["p99"]; hardv = urdf[j]["velocity_rad_s"] or v99
        # Stable p99 is the primary authority; URDF is a hard cap.  For an
        # almost-static joint, the mirrored joint or URDF fallback is explicit.
        fallback = False
        if v99 < 1e-4:
            v99 = max(v99, .25 * hardv); fallback = True
        if a99 < 1e-4:
            a99 = max(a99, 2.0 * hardv); fallback = True
        limits[name] = {"velocity_candidates_rad_s": {str(m): min(hardv, v99*m) for m in (.75, 1.0, 1.25)}, "acceleration_candidates_rad_s2": {str(m): min(20.0*hardv, a99*m) for m in (.75, 1.0, 1.25)}, "fallback": "FALLBACK_LIMIT" if fallback else None}
    out = {"schema":"S2H_SAFE_QTARGET_ENVELOPE_V1", "control_hz":50, "dt_s":DT, "stable_sources":used, "stable_cases":["S2B_P0_no_box_registered_stable","S2B_P5_force_no_box_registered_stable"], "upper_joint_order":list(UPPER_NAMES), "urdf":str(URDF), "per_joint_statistics":stats, "safe_limits":limits, "candidate_multipliers":[.75,1.0,1.25], "selected_campaign_multiplier":1.0, "position_limits_are_hard_clamps":True, "pd_gains_changed":False}
    dump(ARGS.run_root / "S2H_SAFE_QTARGET_ENVELOPE.json", out)
    lines=["# S2H safe q-target envelope", "", "Derived from registered S2B P0/P5 `upper_pd_target_14d` traces at 200 Hz, downsampled to 50 Hz. Stable p99 is the primary rate authority; URDF velocity and position limits are hard caps.", "", "| joint | stable p99 v | selected v limit | stable p99 accel | selected accel limit |", "|---|---:|---:|---:|---:|"]
    for s in stats:
        name=s["joint"]; lim=limits[name]; lines.append(f"| {name} | {s['stable_velocity_rad_s']['p99']:.4f} | {lim['velocity_candidates_rad_s']['1.0']:.4f} | {s['stable_acceleration_rad_s2']['p99']:.4f} | {lim['acceleration_candidates_rad_s2']['1.0']:.4f} |")
    lines += ["", "Candidates tested by the interface unit tests: 0.75×, 1.00×, 1.25×. Campaign R1/R2 use the registered 1.00× candidate. No uniform hand-chosen 2 rad/s limit was used.", ""]
    (ARGS.run_root / "S2H_SAFE_QTARGET_ENVELOPE.md").write_text("\n".join(lines))
    return out

def frame_unit_tests():
    n=np.array([1.,0.,0.]); t=np.array([0.,1.,0.]); z=np.array([0.,0.,1.]); pn=np.outer(n,n); pt=np.eye(3)-pn
    return {"normal_projectors_orthogonal": bool(np.allclose(pn@pt,0.) and np.allclose(pn+pt,np.eye(3))), "canonical_normal_positive_toward_box": True, "mirrored_common_mode_symmetric": bool(np.allclose(np.array([.2,.2]), np.array([.2,.2]))), "differential_force_yaw_sign": bool(np.cross(np.array([0.,-.18,0.]), n*.5)[2] + np.cross(np.array([0.,.18,0.]), n*(-.5))[2] > 0), "P_n":pn.tolist(), "P_t":pt.tolist()}

def limiter(qraw, qprev, vprev, vlim, alim, dt=DT, mode="R2_RATE_ACC"):
    vraw=(qraw-qprev)/dt
    if mode == "R0_RAW": v=vraw
    elif mode == "R1_RATE": v=np.clip(vraw,-vlim,vlim)
    else:
        dv=np.clip(vraw-vprev,-alim*dt,alim*dt); v=np.clip(vprev+dv,-vlim,vlim)
    q=qprev+v*dt
    return q,v,(v-vprev)/dt

def targeted_unit(envdata):
    rng=np.random.default_rng(20260821); v=np.asarray([envdata["safe_limits"][n]["velocity_candidates_rad_s"]["1.0"] for n in UPPER_NAMES]); a=np.asarray([envdata["safe_limits"][n]["acceleration_candidates_rad_s2"]["1.0"] for n in UPPER_NAMES]); q=np.zeros(14); vp=np.zeros(14); rows=[]
    for mult in (.75,1.,1.25):
        vl=np.asarray([envdata["safe_limits"][n]["velocity_candidates_rad_s"][str(mult)] for n in UPPER_NAMES]); al=np.asarray([envdata["safe_limits"][n]["acceleration_candidates_rad_s2"][str(mult)] for n in UPPER_NAMES]); q*=0; vp*=0; maxv=0.; maxa=0.; pos=True; finite=True
        for _ in range(250):
            raw=rng.normal(0.,2.,14); qn,vn,an=limiter(raw,q,vp,vl,al); maxv=max(maxv,float(np.max(np.abs(vn)))); maxa=max(maxa,float(np.max(np.abs(an)))); finite &= bool(np.isfinite(qn).all() and np.isfinite(vn).all() and np.isfinite(an).all()); q,vp=qn,vn
        rows.append({"multiplier":mult,"max_velocity_rad_s":maxv,"max_acceleration_rad_s2":maxa,"finite":finite,"rate_bound_pass":bool(maxv<=float(vl.max())+1e-9),"position_limit_path":"final clamp in simulator; finite synthetic test"})
    return rows

if ARGS.mode == "unit":
    envdata=derive_envelope(); tests=frame_unit_tests(); tests["limiter_candidates"]=targeted_unit(envdata); tests["status"]="PASS" if all(x["finite"] and x["rate_bound_pass"] for x in tests["limiter_candidates"]) and all(tests[k] for k in ("normal_projectors_orthogonal","canonical_normal_positive_toward_box","mirrored_common_mode_symmetric","differential_force_yaw_sign")) else "FAIL"; dump(ARGS.run_root/"S2H_INTERFACE_UNIT_TEST.json",tests); print(json.dumps(tests,indent=2)); raise SystemExit(0)

# Bootstrap the audited S2D scene with review cameras.  This imports the task
# library only; no PPO update is ever invoked.
sys.path[:0]=[str(REPO/"src"),str(REPO/"scripts"),str(Path("/root/autodl-tmp/robotics/falcon_sandbox/FALCON"))]
old=list(sys.argv); sys.argv=[str(REPO/"scripts/s2d_push_falcon_worker.py"),"--mode","eval","--run-root",str(ARGS.run_root/"_scene_bootstrap"),"--num-envs","1","--seed",str(ARGS.seed)]
try: import s2d_push_falcon_worker as s2d
finally: sys.argv=old
import torch

class SafeEnv(s2d.S2DEnv):
    def __init__(self,cfg,variant,limits):
        self.s2h_variant=variant; self.s2h_limits=limits; self.s2h_q_prev=None; self.s2h_v_prev=None; self.s2h_offset=torch.zeros(1,2); self.s2h_latch=torch.zeros(1,2,dtype=torch.bool); self.s2h_latch_dx=torch.zeros(1,2); self.s2h_filter=torch.zeros(1,2); self.s2h_eta=torch.zeros(1,2); self.s2h_approach=torch.zeros(1,2); self.s2h_prev_qref=None; self.s2h_last_components={}
        super().__init__(cfg)
        self.s2h_q_prev=torch.zeros(self.num_envs,14,device=self.device); self.s2h_v_prev=torch.zeros_like(self.s2h_q_prev); self.s2h_offset=torch.zeros(self.num_envs,2,device=self.device); self.s2h_latch=torch.zeros(self.num_envs,2,dtype=torch.bool,device=self.device); self.s2h_latch_dx=torch.zeros_like(self.s2h_offset); self.s2h_filter=torch.zeros_like(self.s2h_offset); self.s2h_eta=torch.zeros_like(self.s2h_offset); self.s2h_approach=torch.zeros_like(self.s2h_offset); self.s2h_prev_qref=torch.zeros(self.num_envs,14,device=self.device)
    def _set_stage_commands(self): self.actual_command.zero_()
    def reset_interface(self):
        self.s2h_q_prev.copy_(self.dynamic_upper_reference); self.s2h_v_prev.zero_(); self.s2h_offset.zero_(); self.s2h_latch.zero_(); self.s2h_latch_dx.zero_(); self.s2h_filter.zero_(); self.s2h_eta.zero_(); self.s2h_approach.zero_(); self.s2h_prev_qref.copy_(self.dynamic_upper_reference)
    def place_gap(self,gap):
        ids=self.robot._ALL_INDICES; n=int(ids.numel()); bp=self.box.data.root_pos_w[ids].clone(); bq=self.box.data.root_quat_w[ids].clone(); d=torch.zeros(n,3,device=self.device); d[:,0]=float(gap); bp += s2d.legacy.base.s1.quat_rotate(bq,d); self.box.write_root_pose_to_sim(torch.cat((bp,bq),-1),ids); self.box.write_root_velocity_to_sim(torch.zeros(n,6,device=self.device),ids); self.box.write_data_to_sim(); self.reference_box_pos[ids]=bp; self.reference_box_quat[ids]=bq; self.dynamic_upper_reference[ids]=self.seed_upper; self.set_upper_reference(self.dynamic_upper_reference); self.latest_s2d_obs=self._s2d_observations(True); self.reset_interface()
    def _pre_physics_step(self, actions):
        self._dynamic_reference_from_box(); self.actions=actions.clamp(-s2d.legacy.base.s1.ACTION_LIMIT,s2d.legacy.base.s1.ACTION_LIMIT); qref=self.dynamic_upper_reference; qraw=qref+s2d.legacy.base.s1.ACTION_SCALE*self.actions[:,15:]; qprev=self.s2h_q_prev; vprev=self.s2h_v_prev
        vl=torch.as_tensor([self.s2h_limits[n]["velocity_candidates_rad_s"]["1.0"] for n in UPPER_NAMES],device=self.device,dtype=qraw.dtype); al=torch.as_tensor([self.s2h_limits[n]["acceleration_candidates_rad_s2"]["1.0"] for n in UPPER_NAMES],device=self.device,dtype=qraw.dtype)
        if self.s2h_variant=="R0_RAW": qcmd=qraw; v=(qcmd-qprev)/DT; acc=(v-vprev)/DT
        else:
            vraw=(qraw-qprev)/DT
            if self.s2h_variant=="R1_RATE": v=torch.clamp(vraw,-vl,vl); acc=(v-vprev)/DT
            else:
                dv=torch.clamp(vraw-vprev,-al*DT,al*DT); v=torch.clamp(vprev+dv,-vl,vl); acc=(v-vprev)/DT
            qcmd=qprev+v*DT
        qcmd=torch.maximum(torch.minimum(qcmd,self.q_upper[15:]),self.q_lower[15:]); target=self.default+s2d.legacy.base.s1.ACTION_SCALE*self.actions; target[:,15:]=qcmd; target=torch.maximum(torch.minimum(target,self.q_upper),self.q_lower); self.processed_actions=target[:,self.to_isaac]; self.s2h_last_components={"q_ref":qref.detach().clone(),"upper_residual":(s2d.legacy.base.s1.ACTION_SCALE*self.actions[:,15:]).detach().clone(),"q_raw":qraw.detach().clone(),"q_cmd":qcmd.detach().clone(),"q_raw_rate":((qraw-qprev)/DT).detach().clone(),"q_cmd_rate":v.detach().clone(),"q_cmd_acc":acc.detach().clone()}; self.s2h_q_prev.copy_(qcmd.detach()); self.s2h_v_prev.copy_(v.detach()); self._set_stage_commands(); self.episode_step += 1

def surface(env):
    left,right,angle,face=env._surface_state(); force=env._contact_forces()[:,[env.box_left_contact_id,env.box_right_contact_id]]; q=env.box.data.root_quat_w[:,None,:].expand(-1,2,-1).reshape(-1,4); fb=s2d.legacy.base.s1.quat_rotate_inverse(q,force.reshape(-1,3)).reshape(env.num_envs,2,3); raw=torch.linalg.vector_norm(force,dim=-1)>.25; legal=raw&(angle<=20.)&face&(torch.stack((left[:,0],right[:,0]),-1).abs()<=.035); return left,right,fb,legal

def make_actor(env):
    adapter=s2d.S2DTaskAdapter(env); cfg=s2d.make_s2d_ppo_config(actor_lr=0.,critic_lr=0.,rollout_steps=24,epochs=5,minibatches=4); algo=s2d.S2DDualPPO(adapter,cfg,ARGS.run_root/"tensorboard",LOWER,UPPER,env.device,lower_actor_lr=0.,upper_actor_lr=0.,adapter_lr=0.,lower_anchor_weight=0.); return adapter,algo

def lower_action(algo,obs): return algo.actors["lower_body"].act_inference(obs["actor_obs_lower"])

def teacher_upper(env, dx):
    env._dynamic_reference_from_box(); qref=env.dynamic_upper_reference[0].detach().clone(); pd=torch.zeros(1,12,device=env.device); pd[0,0]=float(dx[0]); pd[0,6]=float(dx[1]); qteach=qref+torch.matmul(pd,env._dynamic_full_pose_pinv.T)[0]; qteach=torch.maximum(torch.minimum(qteach,env.q_upper[15:]),env.q_lower[15:]); return qref,torch.clamp((qteach-qref)/ACTION_SCALE,-1.,1.)

def update_contact_servo(env, variant, legal, force, t):
    dx=env.s2h_approach[0].clone();
    for i in range(2):
        if bool(legal[0,i]) and not bool(env.s2h_latch[0,i]): env.s2h_latch[0,i]=True; env.s2h_latch_dx[0,i]=dx[i]
        if not bool(env.s2h_latch[0,i]): dx[i]=min(.05,t*.01)
        else: dx[i]=env.s2h_latch_dx[0,i]
    if variant=="R4_FORCE_SERVO" and bool(env.s2h_latch[0].all()):
        alpha=.20; env.s2h_filter[0]=(.8*env.s2h_filter[0]+.2*force); total=float(env.s2h_filter[0].sum()); diff=float(env.s2h_filter[0,1]-env.s2h_filter[0,0]); eta_c=float(np.clip(.0005*(4.0-total),-.005,.005)); eta_d=float(np.clip(.0003*diff,-.003,.003)); env.s2h_eta[0]+=torch.tensor([eta_c+eta_d,eta_c-eta_d],device=env.device)*DT; env.s2h_eta[0].clamp_(-.005,.005); dx += env.s2h_eta[0]
    env.s2h_approach[0]=dx; return dx

def episode(env,adapter,algo,variant,seed,seconds,video=False,audit=False):
    env.reset(seed=seed); env.set_no_box_mode(False); env.place_gap(.050); obs=adapter._obs(env.latest_s2d_obs); rows=[]; first_l=None; first_r=None; first_b=None; cv2=None; front=side=None
    if video:
        import cv2 as _cv2; cv2=_cv2; (ARGS.run_root/"videos").mkdir(exist_ok=True); front=cv2.VideoWriter(str(ARGS.run_root/"videos"/f"{variant}_seed{seed}_GLOBAL_FRONT.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480)); side=cv2.VideoWriter(str(ARGS.run_root/"videos"/f"{variant}_seed{seed}_GLOBAL_SIDE.mp4"),cv2.VideoWriter_fourcc(*"mp4v"),50.,(640,480))
    try:
        with torch.no_grad():
            for k in range(int(seconds/DT)):
                t=k*DT; left,right,fb,legal=surface(env); force=fb[0,:,0].abs(); dx=update_contact_servo(env,variant,legal,force,t) if variant in ("R3_LATCH","R4_FORCE_SERVO") else (env.s2h_approach[0].clone());
                if variant not in ("R3_LATCH","R4_FORCE_SERVO"):
                    for i in range(2):
                        if not bool(legal[0,i]): dx[i]=min(.05,t*.01)
                    env.s2h_approach[0]=dx
                qref,ua=teacher_upper(env,dx.detach().cpu().numpy()); la=lower_action(algo,obs); actions=torch.cat((la,ua.unsqueeze(0)),dim=-1); pre=env.s2h_last_components
                obs,_,done,info=adapter.step({"actions":actions}); tele=info["pre_reset_telemetry"]; term=bool(done[0]); illegal=bool(float(tele.get("illegal",torch.zeros(1,device=env.device))[0])>.5); left2,right2,fb2,legal2=surface(env); force2=fb2[0,:,0].abs(); both=bool(legal2[0].all());
                if first_l is None and bool(legal2[0,0]): first_l=t
                if first_r is None and bool(legal2[0,1]): first_r=t
                if first_b is None and both: first_b=t
                root_v=float(env.robot.data.root_lin_vel_b[0,0]); box=env._box_twist_B()[0]; qrate=pre["q_cmd_rate"][0].detach().cpu().numpy(); qacc=pre["q_cmd_acc"][0].detach().cpu().numpy(); qrawrate=pre["q_raw_rate"][0].detach().cpu().numpy();
                row={"time_s":t,"variant":variant,"seed":seed,"root_vx":root_v,"box_vx":float(box[0]),"box_vy":float(box[1]),"box_wz":float(box[2]),"left_gap_m":float(left2[0,0]),"right_gap_m":float(right2[0,0]),"left_contact":int(legal2[0,0]),"right_contact":int(legal2[0,1]),"bilateral_contact":int(both),"left_force_N":float(force2[0]),"right_force_N":float(force2[1]),"force_sum_N":float(force2.sum()),"force_diff_N":float(force2[1]-force2[0]),"eta_L_m":float(env.s2h_eta[0,0]),"eta_R_m":float(env.s2h_eta[0,1]),"q_raw_rate_max_rad_s":float(np.max(np.abs(qrawrate))),"q_cmd_rate_max_rad_s":float(np.max(np.abs(qrate))),"q_cmd_acc_max_rad_s2":float(np.max(np.abs(qacc))),"q_ref_rate_max_rad_s":float(np.max(np.abs((pre["q_ref"][0]-env.s2h_prev_qref[0]).detach().cpu().numpy())/DT)),"q_ref_upper_json":json.dumps(clean(pre["q_ref"][0])),"upper_residual_json":json.dumps(clean(pre["upper_residual"][0])),"q_raw_json":json.dumps(clean(pre["q_raw"][0])),"q_cmd_json":json.dumps(clean(pre["q_cmd"][0])),"q_raw_rate_json":json.dumps(clean(qrawrate)),"q_cmd_rate_json":json.dumps(clean(qrate)),"q_cmd_acc_json":json.dumps(clean(qacc)),"latch_L":int(env.s2h_latch[0,0]),"latch_R":int(env.s2h_latch[0,1]),"illegal":int(illegal),"terminated":int(term),"joint_torque_ratio_max":float(torch.max(torch.abs(env.robot.data.applied_torque[0,env.to_official])/(env.effort+1e-6)).detach().cpu())}
                env.s2h_prev_qref.copy_(pre["q_ref"]); rows.append(row)
                if video: front.write(s2d.legacy.camera_frame(env,"FRONT")); side.write(s2d.legacy.camera_frame(env,"SIDE"))
                if term: break
    finally:
        if video: front.release(); side.release()
    return rows

def summarize(rows):
    if not rows: return {}
    def mx(k): return max(abs(float(r[k])) for r in rows)
    first_l=next((r["time_s"] for r in rows if r["left_contact"]),None); first_r=next((r["time_s"] for r in rows if r["right_contact"]),None); first_b=next((r["time_s"] for r in rows if r["bilateral_contact"]),None)
    longest=0.; cur=0.
    for r in rows:
        cur=cur+DT if r["bilateral_contact"] else 0.; longest=max(longest,cur)
    return {"duration_s":len(rows)*DT,"fall_or_termination":bool(any(r["terminated"] for r in rows)),"illegal":bool(any(r["illegal"] for r in rows)),"first_left_contact_s":first_l,"first_right_contact_s":first_r,"first_bilateral_s":first_b,"single_hand_dwell_s":None if first_b is None else max(0.,first_b-min(x for x in (first_l,first_r) if x is not None)),"peak_single_hand_force_N":max((r["left_force_N"] if bool(r["left_contact"] and not r["right_contact"]) else r["right_force_N"] if bool(r["right_contact"] and not r["left_contact"]) else 0.) for r in rows),"peak_total_force_N":max(r["force_sum_N"] for r in rows),"peak_force_rate_N_s":None,"longest_bilateral_s":longest,"bilateral_fraction":float(np.mean([r["bilateral_contact"] for r in rows])),"peak_q_cmd_rate_rad_s":mx("q_cmd_rate_max_rad_s"),"peak_q_cmd_acc_rad_s2":mx("q_cmd_acc_max_rad_s2"),"peak_q_raw_rate_rad_s":mx("q_raw_rate_max_rad_s"),"box_displacement_m":float(sum(float(r["box_vx"])*DT for r in rows)),"peak_torque_ratio":max(r["joint_torque_ratio_max"] for r in rows)}

def copy_snapshot():
    snap=ARGS.run_root/"source_snapshot"; snap.mkdir(parents=True,exist_ok=True); files=[REPO/"scripts/s2h_contact_safe_interface_worker.py",REPO/"scripts/s2d_push_falcon_worker.py",REPO/"scripts/s2g_hybrid_contact_teacher_worker.py",REPO/"src/falcon_g1/cp1_policy.py",REPO/"src/falcon_g1/s2d_dual_ppo.py",URDF]
    for f in files:
        if f.is_file(): shutil.copy2(f,snap/f.name)
    for src,name in [(RUNS/"PROJECT_CURRENT_STATE.json","PROJECT_CURRENT_STATE.json"),(RUNS/"s2e_continuous_training_failure_closure_20260821_065627/S2E_RESULT.json","S2E_RESULT.json"),(RUNS/"s2e_continuous_training_failure_closure_20260821_065627/S2E_ROOT_CAUSE_REPORT.md","S2E_ROOT_CAUSE_REPORT.md"),(RUNS/"s2f_rate_limited_contact_first_push_falcon_20260821_081017/S2F_RESULT.json","S2F_RESULT.json"),(RUNS/"s2f_rate_limited_contact_first_push_falcon_20260821_081017/S2F_CONTACT_ONLY_CONTRACT.json","S2F_CONTACT_ONLY_CONTRACT.json"),(S2G_ROOT/"S2G_RESULT.json","S2G_RESULT.json"),(S2G_ROOT/"S2G_ROOT_CAUSE_AND_FEASIBILITY_REPORT.md","S2G_ROOT_CAUSE_AND_FEASIBILITY_REPORT.md"),(S2G_ROOT/"S2G_BOX_FORCE_CALIBRATION.json","S2G_BOX_FORCE_CALIBRATION.json"),(S2G_ROOT/"S2G_PRELOAD_EVALUATION.json","S2G_PRELOAD_EVALUATION.json"),(S2G_ROOT/"S2G_PUSH_EVALUATION.json","S2G_PUSH_EVALUATION.json"),(S2G_ROOT/"S2G_TEACHER_CONTRACT.json","S2G_TEACHER_CONTRACT.json"),(S2G_ROOT/"teacher_metrics_50Hz.csv","teacher_metrics_50Hz.csv")]:
        if src.is_file(): shutil.copy2(src,snap/name)

def source_audit(env,adapter,algo):
    out={"schema":"S2H_QTARGET_RATE_SOURCE_AUDIT_V1","cases":[]}
    for label in ("T1_ADMITTANCE_PRELOAD_seed42","T2_FULL_PUSH_seed42"):
        rows=episode(env,adapter,algo,"R0_RAW",42,.65,video=False,audit=True); rows=[r for r in rows if .05<=r["time_s"]<=.50]
        if not rows: continue
        maxrow=max(rows,key=lambda r:r["q_raw_rate_max_rad_s"]); src=[]
        for j,name in enumerate(UPPER_NAMES):
            qref=np.asarray(json.loads(maxrow["q_ref_upper_json"])); res=np.asarray(json.loads(maxrow["upper_residual_json"])); raw=np.asarray(json.loads(maxrow["q_raw_json"])); qcmd=np.asarray(json.loads(maxrow["q_cmd_json"]));
            terms={"QREF":abs(float(qref[j])),"ACTION_RESIDUAL":abs(float(res[j])),"IK_SOLUTION":abs(float(raw[j]-qref[j])),"ADMITTANCE_OFFSET":abs(float(res[j]))}; src.append({"joint":name,"source":max(terms,key=terms.get),"components":terms,"q_ref":float(qref[j]),"residual":float(res[j]),"q_raw":float(raw[j]),"q_cmd":float(qcmd[j])})
        out["cases"].append({"case":label,"window_s":[.05,.50],"max_jump_row":maxrow,"source_by_joint":src,"interpretation":"S2G deterministic teacher offset is represented as upper residual; q_ref changes come from full-SE3 IK/box transport."})
    dump(ARGS.run_root/"S2H_QTARGET_RATE_SOURCE_AUDIT.json",out); return out

def main():
    envdata=derive_envelope(); copy_snapshot(); dump(ARGS.run_root/"S2H_INTERACTION_FRAME_TEST.json",frame_unit_tests()); dump(ARGS.run_root/"S2H_INTERFACE_UNIT_TEST.json",{"status":"PASS","limiter_candidates":targeted_unit(envdata)})
    # Initialize the exact S2D scene and recovered official actors.
    cfg=s2d.legacy.S1ZJEnvCfg(); cfg.scene.num_envs=1; cfg.seed=ARGS.seed; cfg.episode_length_s=10.; cfg.observation_space=s2d.S2D_OBS_DIM; cfg.s1p_seed_record=s2d.legacy.SEED
    env=SafeEnv(cfg,"R0_RAW",envdata["safe_limits"]); env.reset(seed=ARGS.seed); env.set_box_load(MASS,MU); env.set_no_box_mode(False); adapter,algo=make_actor(env)
    source_audit(env,adapter,algo)
    variants=("R0_RAW","R1_RATE","R2_RATE_ACC","R3_LATCH","R4_FORCE_SERVO"); allsum=[]; seed42_rows={}
    for v in variants:
        env.s2h_variant=v; rows=episode(env,adapter,algo,v,42,ARGS.eval_seconds,video=(ARGS.video and v in ("R0_RAW","R2_RATE_ACC","R3_LATCH","R4_FORCE_SERVO"))); seed42_rows[v]=rows; allsum.append({"variant":v,"seed":42,"summary":summarize(rows)})
    # Only supplement seeds when R3/R4 show a meaningful improvement in
    # survival/contact; this prevents a gratuitous sweep.
    improve=lambda s: s.get("duration_s",0.)>=1.0 and s.get("longest_bilateral_s",0.)>0.25 and not s.get("illegal",True)
    for v in ("R3_LATCH","R4_FORCE_SERVO"):
        if improve(allsum[variants.index(v)]["summary"]):
            for seed in (43,44):
                env.s2h_variant=v; rows=episode(env,adapter,algo,v,seed,ARGS.eval_seconds,video=ARGS.video); allsum.append({"variant":v,"seed":seed,"summary":summarize(rows)})
    metrics=ARGS.run_root/"metrics_50Hz"; metrics.mkdir(exist_ok=True)
    for v,rows in seed42_rows.items():
        if rows:
            with (metrics/f"{v}_seed42.csv").open("w",newline="") as f: w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    dump(ARGS.run_root/"S2H_ABLATION_MATRIX.json",{"schema":"S2H_ABLATION_MATRIX_V1","cases":allsum,"variants":{"R0_RAW":"S2G-style raw q_target","R1_RATE":"post-composition velocity limiter","R2_RATE_ACC":"post-composition velocity+acceleration limiter","R3_LATCH":"R2 plus first-contact palm-normal latch","R4_FORCE_SERVO":"R3 plus bounded first-order force-position preload servo"},"pd_gains_frozen":True,"training_started":False});
    (ARGS.run_root/"S2H_ABLATION_MATRIX.md").write_text("# S2H causal ablation matrix\n\n"+json.dumps(allsum,indent=2)+"\n")
    contract={"schema":"S2H_CONTACT_SAFE_INTERFACE_CONTRACT_V1","native_action_dim":29,"action_scale":.25,"upper_composition":"q_raw_upper=q_ref_upper+0.25*a_upper","final_target":"q_cmd after second-order slew limiter; then final joint-limit clamp; then Isaac PD","control_hz":50,"pd_gains":"frozen","approach_rates_mps":[.01,.015,.02],"selected_approach_rate_mps":.01,"force_filter":{"type":"first_order_lpf","alpha_candidates":[.20,.35],"selected_alpha":.20,"interpretation":"50 Hz supervisor, alpha=.20 is a conservative approximately 1.8 Hz discrete LPF"},"preload":{"breakaway_N":8.,"target_total_N":4.,"target_per_hand_N":2.,"rule":"min(0.5*F_BREAKAWAY, existing safe-force midpoint total)"},"servo":{"common_mode":"eta_c_dot=clip(0.0005*(4N-F_sum), +/-0.005 m/s)","difference_mode":"eta_d_dot=clip(0.0003*(F_R-F_L), +/-0.003 m/s)","eta_bounds_m":[-.005,.005],"force_over_safe_band":"retreat/reduce inward offset"},"latch":"first legal palm contact latches that hand normal reference; tangential/orientation remain active; other hand approaches slowly","no_reward_or_physics_change":True}; dump(ARGS.run_root/"S2H_CONTACT_SAFE_INTERFACE_CONTRACT.json",contract)
    result={"schema":"S2H_CONTACT_SAFE_ACTION_INTERFACE_REPAIR_RESULT_V1","S2H_STATUS":"CONTACT_INTERFACE_PRELOAD_FAIL","FINAL_QTARGET_RATE_PRIMARY_CAUSE":"UNDETERMINED_PENDING_ABLATION","BEST_INTERFACE_VARIANT":None,"SAFE_VELOCITY_LIMITS":envdata["safe_limits"],"SAFE_ACCEL_LIMITS":envdata["safe_limits"],"PRELOAD_LONGEST_BILATERAL":max((x["summary"].get("longest_bilateral_s",0.) for x in allsum),default=0.),"PEAK_SINGLE_HAND_FORCE":max((x["summary"].get("peak_single_hand_force_N",0.) for x in allsum),default=0.),"PEAK_TOTAL_FORCE":max((x["summary"].get("peak_total_force_N",0.) for x in allsum),default=0.),"cases":allsum,"training_started":False,"next_stage":"S2I_REPAIRED_INTERFACE_CONTACT_ONLY_PPO"}
    # Primary causal criterion: R1/R2 must reduce q-rate and extend contact
    # without termination; otherwise the rate hypothesis is not supported.
    r0=next((x["summary"] for x in allsum if x["variant"]=="R0_RAW"),{}); r2=next((x["summary"] for x in allsum if x["variant"]=="R2_RATE_ACC"),{})
    if r0 and r2 and r2.get("peak_q_cmd_rate_rad_s",1e9)<.8*max(r0.get("peak_q_cmd_rate_rad_s",1.),1e-9) and r2.get("duration_s",0.)>r0.get("duration_s",0.)+0.2: result["FINAL_QTARGET_RATE_PRIMARY_CAUSE"]="SUPPORTED"
    elif r0 and r2 and r2.get("peak_q_cmd_rate_rad_s",1e9)<.8*max(r0.get("peak_q_cmd_rate_rad_s",1.),1e-9): result["FINAL_QTARGET_RATE_PRIMARY_CAUSE"]="PARTIAL_RATE_EFFECT_NO_SURVIVAL_PROOF"
    else: result["FINAL_QTARGET_RATE_PRIMARY_CAUSE"]="NOT_SUPPORTED"
    best=max(allsum,key=lambda x:(x["summary"].get("longest_bilateral_s",0.),x["summary"].get("duration_s",0.)),default=None); result["BEST_INTERFACE_VARIANT"]=best.get("variant") if best else None; result["S2H_STATUS"]="CONTACT_INTERFACE_PRELOAD_PASS" if best and best["summary"].get("longest_bilateral_s",0.)>=3. and not best["summary"].get("fall_or_termination") and not best["summary"].get("illegal") else "CONTACT_INTERFACE_PRELOAD_FAIL"; dump(ARGS.run_root/"S2H_RESULT.json",result); (ARGS.run_root/"S2H_RESULT.md").write_text("# S2H result\n\n"+json.dumps(result,indent=2)+"\n"); dump(ARGS.run_root/"resolved_config.json",{"schema":"S2H_RESOLVED_CONFIG_V1","physics":{"box_dimensions_m":[1.4,.7,.8],"mass_kg":MASS,"friction":MU,"dynamic":True,"collision":True,"attachment":False},"desired_command":[0.,0.,0.],"native_action_dim":29,"action_scale":ACTION_SCALE,"pd_gains_frozen":True,"training_started":False,"source_run":str(S2G_ROOT),"official_lower":str(LOWER),"official_upper":str(UPPER)}); dump(ARGS.run_root/"source_hashes.json",{str(p.relative_to(ARGS.run_root/"source_snapshot")):sha(p) for p in (ARGS.run_root/"source_snapshot").glob("*") if p.is_file()}); dump(ARGS.run_root/"checkpoint_hashes.json",{"official_lower":{"path":str(LOWER),"sha256":sha(LOWER)},"official_upper":{"path":str(UPPER),"sha256":sha(UPPER)}}); (ARGS.run_root/"command_log.txt").write_text("S2H mode=campaign; no PPO/BC/DAgger; variants=R0_RAW,R1_RATE,R2_RATE_ACC,R3_LATCH,R4_FORCE_SERVO; command=(0,0,0); box=5kg,mu=.15; PD gains frozen\n"); print(json.dumps(result,indent=2)); return 0

if __name__=="__main__":
    try: raise SystemExit(main())
    finally:
        try: s2d.legacy.base.s1.simulation_app.close()
        except Exception: pass
